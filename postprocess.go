package main

import "sort"

const (
	confThreshold = 0.25 // same thresholds as the Python reference pipeline
	iouThreshold  = 0.45
	numAnchors    = 8400
)

type boundingBox struct {
	x1, y1, x2, y2 float32
	confidence     float32 // YOLO detection score
	classProb      float32 // DenseNet121 output (sigmoid)
	class          int     // 1 if classProb > 0.5, else 0
}

// classNames maps the DenseNet121 output class to its label.
var classNames = [2]string{"normal", "abnormal"}

func (b *boundingBox) iou(other *boundingBox) float32 {
	x1 := max(b.x1, other.x1)
	y1 := max(b.y1, other.y1)
	x2 := min(b.x2, other.x2)
	y2 := min(b.y2, other.y2)

	interArea := max(0, x2-x1) * max(0, y2-y1)
	box1Area := (b.x2 - b.x1) * (b.y2 - b.y1)
	box2Area := (other.x2 - other.x1) * (other.y2 - other.y1)

	return interArea / (box1Area + box2Area - interArea)
}

// processOutput decodes the 1x5x8400 YOLOv8 output (cx, cy, w, h, score),
// scales boxes back to the original image size, and applies non-max
// suppression.
func processOutput(output []float32, originalWidth, originalHeight int) []boundingBox {
	sx := float32(originalWidth) / yoloSize
	sy := float32(originalHeight) / yoloSize

	candidates := make([]boundingBox, 0, 64)
	for idx := 0; idx < numAnchors; idx++ {
		score := output[4*numAnchors+idx]
		if score <= confThreshold {
			continue
		}
		xc, yc := output[idx], output[numAnchors+idx]
		w, h := output[2*numAnchors+idx], output[3*numAnchors+idx]
		candidates = append(candidates, boundingBox{
			x1:         (xc - w/2) * sx,
			y1:         (yc - h/2) * sy,
			x2:         (xc + w/2) * sx,
			y2:         (yc + h/2) * sy,
			confidence: score,
		})
	}

	// Highest score first, so NMS keeps the best box of each overlapping group.
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].confidence > candidates[j].confidence
	})

	kept := make([]boundingBox, 0, len(candidates))
	for _, c := range candidates {
		overlaps := false
		for k := range kept {
			if c.iou(&kept[k]) > iouThreshold {
				overlaps = true
				break
			}
		}
		if !overlaps {
			kept = append(kept, c)
		}
	}
	return kept
}
