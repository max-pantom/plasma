package main

import (
	"fmt"
	"sync"
)

func worker(id int, jobs <-chan int, results chan<- int, wg *sync.WaitGroup) {
	defer wg.Done()
	for j := range jobs {
		results <- j * j
	}
	_ = id
}

func main() {
	jobs, results := make(chan int, 8), make(chan int, 8)
	var wg sync.WaitGroup
	for w := 0; w < 3; w++ {
		wg.Add(1)
		go worker(w, jobs, results, &wg)
	}
	go func() { for i := 1; i <= 5; i++ { jobs <- i }; close(jobs) }()
	go func() { wg.Wait(); close(results) }()
	sum := 0
	for r := range results { sum += r }
	fmt.Println("sum of squares:", sum)
}
