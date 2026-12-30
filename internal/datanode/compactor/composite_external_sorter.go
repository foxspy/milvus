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

package compactor

import (
	"context"
	"fmt"
	sio "io"
	"os"
	"path/filepath"
	"sort"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/apache/arrow/go/v17/arrow/ipc"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

const (
	defaultCompositeSortRunBytes   = uint64(128 << 20)
	defaultCompositeIPCSliceBytes  = int64(2 << 20)
	defaultCompositeMergeFanInCap  = 16
	defaultCompositeSortWriteBytes = uint64(16 << 20)
)

// compositeExternalSorter buffers incoming records up to runMaxBytes in memory,
// spills bounded sorted Arrow IPC runs under storage.OutputSpillRoot() only when
// the input exceeds runMaxBytes (or under compactor memory pressure), and finishes
// by sorting/K-way merge-sorting by sortByFieldIDs directly into the destination
// segment writer so object storage is written only once.
type compositeExternalSorter struct {
	schema       *schemapb.CollectionSchema
	sortByFields []int64
	runMaxBytes  uint64
	sliceBytes   int64

	builder  *storage.RecordBuilder
	spillDir string
	runPaths []string
	nextRun  int
}

func newCompositeExternalSorter(
	schema *schemapb.CollectionSchema,
	sortByFields []int64,
	runMaxBytes uint64,
) *compositeExternalSorter {
	if runMaxBytes == 0 {
		runMaxBytes = defaultCompositeSortRunBytes
	}
	return &compositeExternalSorter{
		schema:       schema,
		sortByFields: sortByFields,
		runMaxBytes:  runMaxBytes,
		sliceBytes:   defaultCompositeIPCSliceBytes,
	}
}

func (s *compositeExternalSorter) BufferedBytes() uint64 {
	if s == nil || s.builder == nil {
		return 0
	}
	return s.builder.GetMemorySize()
}

func (s *compositeExternalSorter) Write(ctx context.Context, r storage.Record) error {
	if r == nil || r.Len() == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.builder == nil {
		s.builder = storage.NewRecordBuilder(s.schema)
	}
	for start := 0; start < r.Len(); {
		limit := s.runMaxBytes
		remaining := limit - min(limit, s.builder.GetMemorySize())
		n := r.Len() - start
		if remaining == 0 {
			if err := s.SpillRun(ctx); err != nil {
				return err
			}
			remaining = limit
		}
		// Copy in bounded chunks so a single large input batch does not double peak memory.
		rows, err := s.rowsWithin(r, start, remaining)
		if err != nil {
			return err
		}
		if rows <= 0 {
			rows = 1
		}
		if rows > n {
			rows = n
		}
		if err := s.builder.Append(r, start, start+rows); err != nil {
			return err
		}
		start += rows
		if s.builder.GetMemorySize() >= s.runMaxBytes {
			if err := s.SpillRun(ctx); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *compositeExternalSorter) rowsWithin(r storage.Record, start int, budget uint64) (int, error) {
	total := r.Len() - start
	if total <= 1 || budget == 0 {
		return 1, nil
	}
	if storage.RecordRangeSize(s.schema, r, start, r.Len()) <= budget {
		return total, nil
	}
	n := sort.Search(total, func(i int) bool {
		return storage.RecordRangeSize(s.schema, r, start, start+i+1) > budget
	})
	return max(1, n), nil
}

func (s *compositeExternalSorter) ensureSpillDir() (string, error) {
	if s.spillDir != "" {
		return s.spillDir, nil
	}
	root := filepath.Join(storage.OutputSpillRoot(), "compactor_composite_sort")
	if err := os.MkdirAll(root, 0o755); err != nil {
		return "", storage.ToMilvusIoError(root, err)
	}
	dir, err := os.MkdirTemp(root, "run-*")
	if err != nil {
		return "", storage.ToMilvusIoError(root, err)
	}
	s.spillDir = dir
	return dir, nil
}

func (s *compositeExternalSorter) SpillRun(ctx context.Context) error {
	if s == nil || s.builder == nil || s.builder.GetRowNum() == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	rec := s.builder.Build()
	defer rec.Release()

	dir, err := s.ensureSpillDir()
	if err != nil {
		return err
	}
	s.nextRun++
	runPath := filepath.Join(dir, fmt.Sprintf("sorted-%06d.arrow", s.nextRun))
	runWriter, err := newLocalSortedRunWriter(runPath, s.schema, s.sliceBytes)
	if err != nil {
		return err
	}
	rr := &singleBatchRecordReader{rec: rec}
	_, _, sortErr := storage.Sort(defaultCompositeSortWriteBytes, s.schema, []storage.RecordReader{rr}, runWriter, nil, s.sortByFields, nil)
	closeErr := runWriter.Close()
	if err := merr.Combine(sortErr, closeErr); err != nil {
		_ = os.Remove(runPath)
		return err
	}
	s.runPaths = append(s.runPaths, runPath)
	return nil
}

func (s *compositeExternalSorter) Finish(ctx context.Context, dst storage.RecordWriter, batchBytes uint64) error {
	defer s.Cleanup()
	if err := ctx.Err(); err != nil {
		return err
	}
	if batchBytes == 0 {
		batchBytes = defaultCompositeSortWriteBytes
	}

	// Fast path: everything fit within a single in-memory run (zero local disk I/O).
	if len(s.runPaths) == 0 {
		if s.builder == nil || s.builder.GetRowNum() == 0 {
			return nil
		}
		rec := s.builder.Build()
		defer rec.Release()
		s.releaseBuilder()
		rr := &singleBatchRecordReader{rec: rec}
		_, _, err := storage.Sort(batchBytes, s.schema, []storage.RecordReader{rr}, dst, nil, s.sortByFields, nil)
		return err
	}

	// Spill any trailing buffered rows so K-way merge streams uniformly from bounded IPC slices.
	if s.builder != nil && s.builder.GetRowNum() > 0 {
		if err := s.SpillRun(ctx); err != nil {
			return err
		}
	}
	s.releaseBuilder()

	// Hierarchical bounded fan-in reduction when there are many runs.
	for len(s.runPaths) > defaultCompositeMergeFanInCap {
		if err := ctx.Err(); err != nil {
			return err
		}
		batchPaths := s.runPaths[:defaultCompositeMergeFanInCap]
		mergedPath, err := s.mergeRunBatchToLocal(ctx, batchPaths)
		if err != nil {
			return err
		}
		for _, p := range batchPaths {
			_ = os.Remove(p)
		}
		s.runPaths = append(s.runPaths[defaultCompositeMergeFanInCap:], mergedPath)
	}

	readers, closeReaders, err := s.openRunReaders(s.runPaths)
	if err != nil {
		return err
	}
	defer closeReaders()

	_, err = storage.MergeSort(batchBytes, s.schema, readers, dst, func(r storage.Record, ri, i int) bool {
		return ctx.Err() == nil
	}, s.sortByFields)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	return err
}

func (s *compositeExternalSorter) mergeRunBatchToLocal(ctx context.Context, paths []string) (string, error) {
	dir, err := s.ensureSpillDir()
	if err != nil {
		return "", err
	}
	s.nextRun++
	outPath := filepath.Join(dir, fmt.Sprintf("merged-%06d.arrow", s.nextRun))
	outWriter, err := newLocalSortedRunWriter(outPath, s.schema, s.sliceBytes)
	if err != nil {
		return "", err
	}
	readers, closeReaders, err := s.openRunReaders(paths)
	if err != nil {
		_ = outWriter.Close()
		_ = os.Remove(outPath)
		return "", err
	}
	_, mergeErr := storage.MergeSort(defaultCompositeSortWriteBytes, s.schema, readers, outWriter, func(r storage.Record, ri, i int) bool {
		return ctx.Err() == nil
	}, s.sortByFields)
	closeReaders()
	closeErr := outWriter.Close()
	if ctxErr := ctx.Err(); ctxErr != nil && mergeErr == nil {
		mergeErr = ctxErr
	}
	if err := merr.Combine(mergeErr, closeErr); err != nil {
		_ = os.Remove(outPath)
		return "", err
	}
	return outPath, nil
}

func (s *compositeExternalSorter) openRunReaders(paths []string) ([]storage.RecordReader, func(), error) {
	readers := make([]storage.RecordReader, 0, len(paths))
	closeAll := func() {
		for _, r := range readers {
			if r != nil {
				_ = r.Close()
			}
		}
	}
	for _, p := range paths {
		rr, err := newLocalSortedRunReader(p, s.schema)
		if err != nil {
			closeAll()
			return nil, nil, err
		}
		readers = append(readers, rr)
	}
	return readers, closeAll, nil
}

func (s *compositeExternalSorter) releaseBuilder() {
	if s.builder != nil {
		s.builder.Release()
		s.builder = nil
	}
}

func (s *compositeExternalSorter) Cleanup() {
	if s == nil {
		return
	}
	s.releaseBuilder()
	if s.spillDir != "" {
		if err := os.RemoveAll(s.spillDir); err != nil {
			mlog.Warn(context.Background(), "failed to remove composite external sort spill dir",
				mlog.String("dir", s.spillDir), mlog.Err(err))
		}
		s.spillDir = ""
	}
	s.runPaths = nil
}

type singleBatchRecordReader struct {
	rec  storage.Record
	done bool
}

func (r *singleBatchRecordReader) Next() (storage.Record, error) {
	if r.done || r.rec == nil {
		return nil, sio.EOF
	}
	r.done = true
	return r.rec, nil
}

func (r *singleBatchRecordReader) Close() error {
	return nil
}

type localSortedRunWriter struct {
	file       *os.File
	iw         *ipc.Writer
	schema     *arrow.Schema
	fields     []*schemapb.FieldSchema
	sliceBytes int64
}

func newLocalSortedRunWriter(path string, schema *schemapb.CollectionSchema, sliceBytes int64) (*localSortedRunWriter, error) {
	file, err := os.Create(path)
	if err != nil {
		return nil, storage.ToMilvusIoError(path, err)
	}
	arrowSchema, err := storage.ConvertToArrowSchema(schema, false)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	if sliceBytes <= 0 {
		sliceBytes = defaultCompositeIPCSliceBytes
	}
	return &localSortedRunWriter{
		file:       file,
		iw:         ipc.NewWriter(file, ipc.WithSchema(arrowSchema)),
		schema:     arrowSchema,
		fields:     typeutil.GetAllFieldSchemas(schema),
		sliceBytes: sliceBytes,
	}, nil
}

func (w *localSortedRunWriter) Write(r storage.Record) error {
	if r == nil || r.Len() == 0 {
		return nil
	}
	arrays := make([]arrow.Array, len(w.fields))
	for i, field := range w.fields {
		arrays[i] = r.Column(field.GetFieldID())
	}
	rec := array.NewRecord(w.schema, arrays, int64(r.Len()))
	defer rec.Release()
	for start := int64(0); start < rec.NumRows(); {
		n := sort.Search(int(rec.NumRows()-start), func(i int) bool {
			var size uint64
			for _, col := range arrays {
				data := array.NewSliceData(col.Data(), start, start+int64(i)+1)
				size += storage.ActualSizeInBytes(data)
				data.Release()
			}
			return size > uint64(w.sliceBytes)
		})
		end := start + int64(max(1, n))
		piece := rec.NewSlice(start, end)
		err := w.iw.Write(piece)
		piece.Release()
		if err != nil {
			return storage.ToMilvusIoError(w.file.Name(), err)
		}
		start = end
	}
	return nil
}

func (w *localSortedRunWriter) GetWrittenUncompressed() uint64 { return 0 }

func (w *localSortedRunWriter) Close() error {
	var iwErr, fileErr error
	if w.iw != nil {
		iwErr = w.iw.Close()
		w.iw = nil
	}
	if w.file != nil {
		fileErr = w.file.Close()
		w.file = nil
	}
	return merr.Combine(iwErr, fileErr)
}

type localSortedRunReader struct {
	file      *os.File
	reader    *ipc.Reader
	field2Col map[storage.FieldID]int
}

func newLocalSortedRunReader(path string, schema *schemapb.CollectionSchema) (*localSortedRunReader, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, storage.ToMilvusIoError(path, err)
	}
	reader, err := ipc.NewReader(file)
	if err != nil {
		_ = file.Close()
		return nil, storage.ToMilvusIoError(path, err)
	}
	field2Col := make(map[storage.FieldID]int)
	for i, field := range typeutil.GetAllFieldSchemas(schema) {
		field2Col[field.GetFieldID()] = i
	}
	return &localSortedRunReader{
		file:      file,
		reader:    reader,
		field2Col: field2Col,
	}, nil
}

func (r *localSortedRunReader) Next() (storage.Record, error) {
	if !r.reader.Next() {
		if err := r.reader.Err(); err != nil {
			return nil, err
		}
		return nil, sio.EOF
	}
	return storage.NewSimpleArrowRecord(r.reader.Record(), r.field2Col), nil
}

func (r *localSortedRunReader) Close() error {
	if r == nil {
		return nil
	}
	if r.reader != nil {
		r.reader.Release()
		r.reader = nil
	}
	if r.file != nil {
		err := r.file.Close()
		r.file = nil
		return err
	}
	return nil
}
