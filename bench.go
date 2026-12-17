package main

import (
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// benchmark runs the full pipeline on every image in dir, one goroutine per
// image, sharing the pool. Images are decoded before the clock starts, so
// the time covers preprocessing, both models and postprocessing.
func benchmark(dir string) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var images []image.Image
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext != ".jpg" && ext != ".jpeg" && ext != ".png" {
			continue
		}
		f, err := os.Open(filepath.Join(dir, e.Name()))
		if err != nil {
			return err
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", e.Name(), err)
		}
		images = append(images, img)
	}
	if len(images) == 0 {
		return fmt.Errorf("no images in %s", dir)
	}

	// Warm up every pipeline once so the first runs don't skew the timing.
	var wg sync.WaitGroup
	for i := 0; i < pool.Size; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); pool.Run(images[0]) }()
	}
	wg.Wait()

	var mu sync.Mutex
	cells, errs := 0, 0
	start := time.Now()
	for _, img := range images {
		wg.Add(1)
		go func(img image.Image) {
			defer wg.Done()
			_, boxes, err := pool.Run(img)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				errs++
				return
			}
			cells += len(boxes)
		}(img)
	}
	wg.Wait()
	elapsed := time.Since(start)

	fmt.Printf("images:    %d (errors: %d)\n", len(images), errs)
	fmt.Printf("cells:     %d detected and classified\n", cells)
	fmt.Printf("pipelines: %d\n", pool.Size)
	fmt.Printf("total:     %.2f s\n", elapsed.Seconds())
	fmt.Printf("per image: %.3f s\n", elapsed.Seconds()/float64(len(images)))
	return nil
}
