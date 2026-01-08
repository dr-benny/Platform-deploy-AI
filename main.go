package main

import (
	"image"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"net/http"
	"sync"
)

var (
	globalSession *ModelSession
	sessionMutex  sync.Mutex
)

func detectHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Invalid method, use POST", http.StatusMethodNotAllowed)
		return
	}

	// 1. Receive file
	file, _, err := r.FormFile("image")
	if err != nil {
		http.Error(w, "Error retrieving image", http.StatusBadRequest)
		return
	}
	defer file.Close()

	// 2. Decode image
	img, _, err := image.Decode(file)
	if err != nil {
		http.Error(w, "Error decoding image", http.StatusBadRequest)
		return
	}

	// 3. Inference (Thread-safe)
	sessionMutex.Lock()
	originalWidth := img.Bounds().Dx()
	originalHeight := img.Bounds().Dy()

	err = prepareInput(img, globalSession.Input)
	if err != nil {
		sessionMutex.Unlock()
		log.Printf("Prepare input error: %v", err)
		http.Error(w, "Prepare input error", http.StatusInternalServerError)
		return
	}

	err = globalSession.Session.Run()
	if err != nil {
		sessionMutex.Unlock()
		log.Printf("Inference error: %v", err)
		http.Error(w, "Inference error", http.StatusInternalServerError)
		return
	}

	// Copy output data so we can unlock early if needed, or just process here
	boxes := processOutput(globalSession.Output.GetData(), originalWidth, originalHeight)
	sessionMutex.Unlock()

	// 4. Draw boxes and return image
	w.Header().Set("Content-Type", "image/jpeg")
	err = drawBoxes(img, w, boxes)
	if err != nil {
		log.Printf("Error encoding response: %v", err)
	}
}

func main() {
	var err error
	globalSession, err = initSession()
	if err != nil {
		log.Fatalf("Error initializing model: %v", err)
	}
	defer globalSession.Destroy()

	log.Println("Model loaded. Starting server on :8080...")

	// Serve static files from ./public
	fs := http.FileServer(http.Dir("./public"))
	http.Handle("/", fs)

	http.HandleFunc("/detect", detectHandler)

	if err := http.ListenAndServe(":8080", nil); err != nil {
		log.Fatalf("Server failed: %v", err)
	}
}
