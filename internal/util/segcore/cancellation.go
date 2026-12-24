// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package segcore

/*
#cgo pkg-config: milvus_core

#include "segcore/segment_c.h"
*/
import "C"

import (
	"context"
	"sync"
	"unsafe"
)

// CancellationGuard manages a C cancellation source with proper lifecycle management.
// Uses context.AfterFunc so normal (uncanceled) calls incur zero goroutine or channel allocations.
type CancellationGuard struct {
	mu       sync.Mutex
	source   C.CLoadCancellationSource
	released bool
	stop     func() bool
}

// NewCancellationGuard creates a new CancellationGuard that monitors the provided
// context for cancellation and propagates it to the C layer.
func NewCancellationGuard(ctx context.Context) *CancellationGuard {
	source := C.NewLoadCancellationSource()
	guard := &CancellationGuard{
		source: source,
	}
	if ctx != nil && ctx.Done() != nil {
		guard.stop = context.AfterFunc(ctx, func() {
			guard.mu.Lock()
			defer guard.mu.Unlock()
			if !guard.released {
				C.CancelLoadCancellationSource(guard.source)
			}
		})
	}
	return guard
}

// Source returns the underlying C cancellation source handle.
func (g *CancellationGuard) Source() unsafe.Pointer {
	return unsafe.Pointer(g.source)
}

// Close releases the cancellation guard resources, synchronizing with any
// concurrent cancellation callback to prevent use-after-free.
func (g *CancellationGuard) Close() {
	if g.stop != nil {
		g.stop()
	}
	g.mu.Lock()
	if g.released {
		g.mu.Unlock()
		return
	}
	g.released = true
	source := g.source
	g.mu.Unlock()
	C.ReleaseLoadCancellationSource(source)
}
