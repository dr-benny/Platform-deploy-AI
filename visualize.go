package main

import (
	"fmt"
	"image"
	"image/jpeg"
	"io"

	"github.com/fogleman/gg"
)

const fontPath = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

// drawBoxes draws each cell's box, colored by class (green = normal,
// magenta = abnormal, the same colors as the research notebooks), and
// writes the result as a JPEG.
func drawBoxes(img image.Image, w io.Writer, boxes []boundingBox) error {
	dc := gg.NewContextForImage(img)
	dc.SetLineWidth(2)
	fontLoaded := dc.LoadFontFace(fontPath, 14) == nil

	for _, box := range boxes {
		if box.class == 0 {
			dc.SetRGB(0, 0.8, 0)
		} else {
			dc.SetRGB(1, 0, 1)
		}
		dc.DrawRectangle(float64(box.x1), float64(box.y1), float64(box.x2-box.x1), float64(box.y2-box.y1))
		dc.Stroke()

		if fontLoaded {
			label := fmt.Sprintf("%s %.2f", classNames[box.class], box.classProb)
			dc.DrawStringAnchored(label, float64(box.x1)+2, float64(box.y1)-4, 0, 0)
		}
	}

	return jpeg.Encode(w, dc.Image(), &jpeg.Options{Quality: 90})
}
