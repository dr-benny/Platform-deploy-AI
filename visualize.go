package main

import (
	"fmt"
	"image"
	"image/jpeg"
	"io"

	"github.com/fogleman/gg"
)

const (
	fontPath = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
)

func drawBoxes(img image.Image, w io.Writer, boxes []boundingBox) error {
	dc := gg.NewContextForImage(img)
	dc.SetLineWidth(1)
	fontLoaded := false
	if err := dc.LoadFontFace(fontPath, 14); err == nil {
		fontLoaded = true
	}

	for _, box := range boxes {
		// Draw rectangle
		dc.SetRGB(1, 0, 0) // red
		dc.DrawRectangle(float64(box.x1), float64(box.y1), float64(box.x2-box.x1), float64(box.y2-box.y1))
		dc.Stroke()

		// Draw label
		if fontLoaded {
			label := fmt.Sprintf("%s (%.2f)", box.label, box.confidence)
			dc.SetRGB(0, 0, 1)
			dc.DrawStringAnchored(label, float64(box.x1)+4, float64(box.y1)-4, 0, 1)
		}
	}

	return jpeg.Encode(w, dc.Image(), &jpeg.Options{Quality: 90})
}
