package main

import (
	"fmt"
	"image"
	"image/draw"
	"math"
	"os"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	yoloModelPath       = "./model.onnx"
	classifierModelPath = "./densenet121_cric.onnx"

	yoloSize = 640 // YOLOv8n input is 1x3x640x640
	cropSize = 90  // DenseNet121 input is Nx90x90x3
)

// sharedLibPath can be overridden with ORT_LIB_PATH.
func sharedLibPath() string {
	if p := os.Getenv("ORT_LIB_PATH"); p != "" {
		return p
	}
	return "./onnxruntime-linux-x64-1.23.2/lib/libonnxruntime.so"
}

// initRuntime loads the ONNX Runtime shared library. Call it once.
func initRuntime() error {
	ort.SetSharedLibraryPath(sharedLibPath())
	if err := ort.InitializeEnvironment(); err != nil {
		return fmt.Errorf("initializing ONNX Runtime: %w", err)
	}
	return nil
}

// Pipeline holds one YOLOv8n session and one DenseNet121 session.
// A Pipeline is not safe for concurrent use: take it from a Pool.
type Pipeline struct {
	yolo       *ort.AdvancedSession
	yoloInput  *ort.Tensor[float32]
	yoloOutput *ort.Tensor[float32]
	classifier *ort.DynamicAdvancedSession
}

func newSessionOptions(threads int) (*ort.SessionOptions, error) {
	options, err := ort.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	if err := options.SetIntraOpNumThreads(threads); err != nil {
		options.Destroy()
		return nil, err
	}
	if err := options.SetInterOpNumThreads(1); err != nil {
		options.Destroy()
		return nil, err
	}
	return options, nil
}

// newPipeline creates both sessions. threads is ONNX Runtime's intra-op
// thread count per session; with a pool of several pipelines, 1 is best
// because the parallelism comes from running pipelines side by side.
func newPipeline(threads int) (*Pipeline, error) {
	options, err := newSessionOptions(threads)
	if err != nil {
		return nil, fmt.Errorf("creating session options: %w", err)
	}
	defer options.Destroy()

	p := &Pipeline{}
	p.yoloInput, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 3, yoloSize, yoloSize))
	if err != nil {
		return nil, fmt.Errorf("creating YOLO input tensor: %w", err)
	}
	p.yoloOutput, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 5, 8400))
	if err != nil {
		p.Destroy()
		return nil, fmt.Errorf("creating YOLO output tensor: %w", err)
	}
	p.yolo, err = ort.NewAdvancedSession(yoloModelPath,
		[]string{"images"}, []string{"output0"},
		[]ort.ArbitraryTensor{p.yoloInput}, []ort.ArbitraryTensor{p.yoloOutput},
		options)
	if err != nil {
		p.Destroy()
		return nil, fmt.Errorf("creating YOLO session: %w", err)
	}
	// The classifier batch size changes with the number of cells found,
	// so it uses a dynamic session that takes tensors at run time.
	p.classifier, err = ort.NewDynamicAdvancedSession(classifierModelPath,
		[]string{"input"}, []string{"dense_9"}, options)
	if err != nil {
		p.Destroy()
		return nil, fmt.Errorf("creating DenseNet session: %w", err)
	}
	return p, nil
}

func (p *Pipeline) Destroy() {
	if p.yolo != nil {
		p.yolo.Destroy()
	}
	if p.classifier != nil {
		p.classifier.Destroy()
	}
	if p.yoloInput != nil {
		p.yoloInput.Destroy()
	}
	if p.yoloOutput != nil {
		p.yoloOutput.Destroy()
	}
}

// toRGBA copies any image into an RGBA image whose bounds start at (0, 0).
func toRGBA(img image.Image) *image.RGBA {
	b := img.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Src)
	return dst
}

// resizeLinear resizes the src rectangle of img to w x h with bilinear
// interpolation and half-pixel centers, the same sampling as OpenCV's
// cv2.resize(INTER_LINEAR) used in the research notebooks. It returns
// packed RGB bytes.
func resizeLinear(img *image.RGBA, src image.Rectangle, w, h int) []uint8 {
	out := make([]uint8, w*h*3)
	sw, sh := src.Dx(), src.Dy()
	scaleX := float32(sw) / float32(w)
	scaleY := float32(sh) / float32(h)

	for y := 0; y < h; y++ {
		fy := (float32(y)+0.5)*scaleY - 0.5
		y0 := int(math.Floor(float64(fy)))
		dy := fy - float32(y0)
		y1 := y0 + 1
		y0 = clamp(y0, 0, sh-1)
		y1 = clamp(y1, 0, sh-1)
		row0 := img.PixOffset(src.Min.X, src.Min.Y+y0)
		row1 := img.PixOffset(src.Min.X, src.Min.Y+y1)

		for x := 0; x < w; x++ {
			fx := (float32(x)+0.5)*scaleX - 0.5
			x0 := int(math.Floor(float64(fx)))
			dx := fx - float32(x0)
			x1 := x0 + 1
			x0 = clamp(x0, 0, sw-1)
			x1 = clamp(x1, 0, sw-1)

			for c := 0; c < 3; c++ {
				p00 := float32(img.Pix[row0+x0*4+c])
				p01 := float32(img.Pix[row0+x1*4+c])
				p10 := float32(img.Pix[row1+x0*4+c])
				p11 := float32(img.Pix[row1+x1*4+c])
				top := p00 + (p01-p00)*dx
				bottom := p10 + (p11-p10)*dx
				out[(y*w+x)*3+c] = uint8(top + (bottom-top)*dy + 0.5)
			}
		}
	}
	return out
}

func clamp(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// prepareYOLOInput resizes the image to 640x640 and writes it into the
// tensor as planar RGB (CHW) scaled to 0..1.
func prepareYOLOInput(img *image.RGBA, dst *ort.Tensor[float32]) {
	rgb := resizeLinear(img, img.Bounds(), yoloSize, yoloSize)
	data := dst.GetData()
	plane := yoloSize * yoloSize
	for i := 0; i < plane; i++ {
		data[i] = float32(rgb[i*3]) / 255
		data[plane+i] = float32(rgb[i*3+1]) / 255
		data[2*plane+i] = float32(rgb[i*3+2]) / 255
	}
}

// cropBatch cuts each box out of the image, resizes it to 90x90 and packs
// all crops into one NHWC float tensor, scaled to 0..1.
func cropBatch(img *image.RGBA, boxes []boundingBox) []float32 {
	per := cropSize * cropSize * 3
	data := make([]float32, len(boxes)*per)
	bounds := img.Bounds()
	for n, box := range boxes {
		r := image.Rect(int(box.x1), int(box.y1), int(box.x2), int(box.y2)).Intersect(bounds)
		if r.Empty() {
			continue // leave a black crop, as the reference pipeline does
		}
		rgb := resizeLinear(img, r, cropSize, cropSize)
		out := data[n*per : (n+1)*per]
		for i, v := range rgb {
			out[i] = float32(v) / 255
		}
	}
	return data
}

// classify runs DenseNet121 once on all crops and fills in each box's
// class probability and class (0 = normal, 1 = abnormal).
func (p *Pipeline) classify(img *image.RGBA, boxes []boundingBox) error {
	if len(boxes) == 0 {
		return nil
	}
	n := int64(len(boxes))
	input, err := ort.NewTensor(ort.NewShape(n, cropSize, cropSize, 3), cropBatch(img, boxes))
	if err != nil {
		return fmt.Errorf("creating classifier input: %w", err)
	}
	defer input.Destroy()
	output, err := ort.NewEmptyTensor[float32](ort.NewShape(n, 1))
	if err != nil {
		return fmt.Errorf("creating classifier output: %w", err)
	}
	defer output.Destroy()

	if err := p.classifier.Run([]ort.Value{input}, []ort.Value{output}); err != nil {
		return fmt.Errorf("running classifier: %w", err)
	}
	for i, prob := range output.GetData() {
		boxes[i].classProb = prob
		if prob > 0.5 {
			boxes[i].class = 1
		}
	}
	return nil
}

// Run detects cells with YOLOv8n, then classifies every cell with DenseNet121.
func (p *Pipeline) Run(img image.Image) (*image.RGBA, []boundingBox, error) {
	rgba := toRGBA(img)
	prepareYOLOInput(rgba, p.yoloInput)
	if err := p.yolo.Run(); err != nil {
		return nil, nil, fmt.Errorf("running YOLO: %w", err)
	}
	b := rgba.Bounds()
	boxes := processOutput(p.yoloOutput.GetData(), b.Dx(), b.Dy())
	if err := p.classify(rgba, boxes); err != nil {
		return nil, nil, err
	}
	return rgba, boxes, nil
}

// Pool hands out pipelines to concurrent callers. Each goroutine takes a
// pipeline, runs it and puts it back, so up to Size images are processed
// at the same time and nothing else needs a lock.
type Pool struct {
	pipelines chan *Pipeline
	Size      int
}

func NewPool(size, threads int) (*Pool, error) {
	pool := &Pool{pipelines: make(chan *Pipeline, size), Size: size}
	for i := 0; i < size; i++ {
		p, err := newPipeline(threads)
		if err != nil {
			pool.Destroy()
			return nil, err
		}
		pool.pipelines <- p
	}
	return pool, nil
}

func (pool *Pool) Run(img image.Image) (*image.RGBA, []boundingBox, error) {
	p := <-pool.pipelines
	defer func() { pool.pipelines <- p }()
	return p.Run(img)
}

func (pool *Pool) Destroy() {
	close(pool.pipelines)
	for p := range pool.pipelines {
		p.Destroy()
	}
}
