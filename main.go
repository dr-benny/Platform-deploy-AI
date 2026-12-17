package main

import (
	"encoding/json"
	"flag"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"net/http"
	"os"
	"runtime"
	"strconv"
)

var pool *Pool

type cellJSON struct {
	Box        [4]float32 `json:"box"` // x1, y1, x2, y2 in original pixels
	Confidence float32    `json:"confidence"`
	Class      int        `json:"class"`
	Label      string     `json:"label"` // "normal" or "abnormal"
	ClassProb  float32    `json:"class_prob"`
}

type detectResponse struct {
	Width  int        `json:"width"`
	Height int        `json:"height"`
	Cells  []cellJSON `json:"cells"`
}

// runOnUpload decodes the "image" form field and runs the pipeline on it.
// Each request is served on its own goroutine by net/http; the pool limits
// how many run inference at once.
func runOnUpload(w http.ResponseWriter, r *http.Request) (*image.RGBA, []boundingBox, bool) {
	if r.Method != http.MethodPost {
		http.Error(w, "Invalid method, use POST", http.StatusMethodNotAllowed)
		return nil, nil, false
	}
	file, _, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "Error retrieving image", http.StatusBadRequest)
		return nil, nil, false
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		http.Error(w, "Error decoding image", http.StatusBadRequest)
		return nil, nil, false
	}

	rgba, boxes, err := pool.Run(img)
	if err != nil {
		log.Printf("Inference error: %v", err)
		http.Error(w, "Inference error", http.StatusInternalServerError)
		return nil, nil, false
	}
	return rgba, boxes, true
}

// detectHandler returns the image with boxes drawn on it.
func detectHandler(w http.ResponseWriter, r *http.Request) {
	img, boxes, ok := runOnUpload(w, r)
	if !ok {
		return
	}
	w.Header().Set("Content-Type", "image/jpeg")
	if err := drawBoxes(img, w, boxes); err != nil {
		log.Printf("Error encoding response: %v", err)
	}
}

// detectJSONHandler returns the detected cells as JSON.
func detectJSONHandler(w http.ResponseWriter, r *http.Request) {
	img, boxes, ok := runOnUpload(w, r)
	if !ok {
		return
	}
	resp := detectResponse{Width: img.Bounds().Dx(), Height: img.Bounds().Dy(), Cells: make([]cellJSON, len(boxes))}
	for i, b := range boxes {
		resp.Cells[i] = cellJSON{
			Box:        [4]float32{b.x1, b.y1, b.x2, b.y2},
			Confidence: b.confidence,
			Class:      b.class,
			Label:      classNames[b.class],
			ClassProb:  b.classProb,
		}
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

func main() {
	benchDir := flag.String("bench", "", "benchmark the pipeline on every image in this folder, then exit")
	flag.Parse()

	poolSize := envInt("POOL_SIZE", runtime.NumCPU())
	threads := envInt("ORT_THREADS", 1)

	if err := initRuntime(); err != nil {
		log.Fatal(err)
	}
	var err error
	pool, err = NewPool(poolSize, threads)
	if err != nil {
		log.Fatalf("Error loading models: %v", err)
	}
	defer pool.Destroy()

	if *benchDir != "" {
		if err := benchmark(*benchDir); err != nil {
			log.Fatal(err)
		}
		return
	}

	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}
	log.Printf("Loaded %d pipelines (YOLOv8n + DenseNet121, %d ORT thread each). Listening on :%s", poolSize, threads, port)

	http.Handle("/", http.FileServer(http.Dir("./public")))
	http.HandleFunc("/detect", detectHandler)
	http.HandleFunc("/detect.json", detectJSONHandler)
	log.Fatal(http.ListenAndServe(":"+port, nil))
}
