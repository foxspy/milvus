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

package tracer

import (
	"context"
	"sync"
	"sync/atomic"

	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/stats"
)

var (
	dynamicServerHandler *dynamicOtelGrpcStatsHandler
	initServerOnce       sync.Once
	dynamicClientHandler *dynamicOtelGrpcStatsHandler
	initClientOnce       sync.Once
)

// dynamicOtelGrpcStatsHandler wraps otelgprc.StatsHandler
// to implement runtime configuration update.
type dynamicOtelGrpcStatsHandler struct {
	handler atomic.Pointer[stats.Handler]
}

func isNoopTracerProvider() bool {
	_, ok := otel.GetTracerProvider().(noop.TracerProvider)
	return ok
}

type metadataCarrier metadata.MD

func (m metadataCarrier) Get(key string) string {
	vals := metadata.MD(m).Get(key)
	if len(vals) == 0 {
		return ""
	}
	return vals[0]
}

func (m metadataCarrier) Set(key, val string) {
	metadata.MD(m).Set(key, val)
}

func (m metadataCarrier) Keys() []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// noopServerStatsHandler skips otelgrpc span/metric attribute allocations when
// tracing is disabled, while still extracting incoming traceparent /
// client_request_id headers so mlog logs traceID cleanly.
type noopServerStatsHandler struct{}

func (noopServerStatsHandler) TagRPC(ctx context.Context, info *stats.RPCTagInfo) context.Context {
	if info != nil && !shouldTraceMethod(info.FullMethodName) {
		return ctx
	}
	md, ok := metadata.FromIncomingContext(ctx)
	if !ok || len(md) == 0 {
		return ctx
	}
	hasTraceParent := len(md["traceparent"]) > 0
	hasBaggage := len(md["baggage"]) > 0
	hasClientReqID := len(md[clientRequestIDKey]) > 0 || len(md[clientRequestIDKeyLegacy]) > 0
	if !hasTraceParent && !hasBaggage && !hasClientReqID {
		return ctx
	}
	carrier := metadataCarrier(md)
	if hasTraceParent {
		ctx = (propagation.TraceContext{}).Extract(ctx, carrier)
	}
	if hasBaggage {
		ctx = (propagation.Baggage{}).Extract(ctx, carrier)
	}
	if hasClientReqID {
		ctx = (clientRequestIDPropagator{}).Extract(ctx, carrier)
	}
	return ctx
}

func (noopServerStatsHandler) HandleRPC(context.Context, stats.RPCStats) {}
func (noopServerStatsHandler) TagConn(ctx context.Context, _ *stats.ConnTagInfo) context.Context {
	return ctx
}
func (noopServerStatsHandler) HandleConn(context.Context, stats.ConnStats) {}

// noopClientStatsHandler skips otelgrpc span/metric attribute allocations when
// tracing is disabled, while forwarding any active traceID / baggage in ctx.
type noopClientStatsHandler struct{}

func (noopClientStatsHandler) TagRPC(ctx context.Context, info *stats.RPCTagInfo) context.Context {
	if info != nil && !shouldTraceMethod(info.FullMethodName) {
		return ctx
	}
	hasSpan := trace.SpanContextFromContext(ctx).IsValid()
	hasBaggage := len(baggage.FromContext(ctx).Members()) > 0
	if !hasSpan && !hasBaggage {
		return ctx
	}
	md, ok := metadata.FromOutgoingContext(ctx)
	if ok {
		md = md.Copy()
	} else {
		md = metadata.MD{}
	}
	carrier := metadataCarrier(md)
	if hasSpan {
		(propagation.TraceContext{}).Inject(ctx, carrier)
	}
	if hasBaggage {
		(propagation.Baggage{}).Inject(ctx, carrier)
	}
	return metadata.NewOutgoingContext(ctx, md)
}

func (noopClientStatsHandler) HandleRPC(context.Context, stats.RPCStats) {}
func (noopClientStatsHandler) TagConn(ctx context.Context, _ *stats.ConnTagInfo) context.Context {
	return ctx
}
func (noopClientStatsHandler) HandleConn(context.Context, stats.ConnStats) {}

func buildServerStatsHandler() stats.Handler {
	if isNoopTracerProvider() {
		return noopServerStatsHandler{}
	}
	return otelgrpc.NewServerHandler(getServerHandlerOpts()...)
}

func buildClientStatsHandler() stats.Handler {
	if isNoopTracerProvider() {
		return noopClientStatsHandler{}
	}
	return otelgrpc.NewClientHandler(
		otelgrpc.WithInterceptorFilter(filterFunc),
		otelgrpc.WithTracerProvider(otel.GetTracerProvider()),
	)
}

func getDynamicServerHandler() *dynamicOtelGrpcStatsHandler {
	initServerOnce.Do(func() {
		statsHandler := buildServerStatsHandler()

		dynamicServerHandler = &dynamicOtelGrpcStatsHandler{}
		dynamicServerHandler.handler.Store(&statsHandler)
	})

	return dynamicServerHandler
}

func getDynamicClientHandler() *dynamicOtelGrpcStatsHandler {
	initClientOnce.Do(func() {
		statsHandler := buildClientStatsHandler()

		dynamicClientHandler = &dynamicOtelGrpcStatsHandler{}
		dynamicClientHandler.handler.Store(&statsHandler)
	})

	return dynamicClientHandler
}

// GetDynamicOtelGrpcServerStatsHandler returns the singleton instance of grpc server stats.Handler
func GetDynamicOtelGrpcServerStatsHandler() stats.Handler {
	return getDynamicServerHandler()
}

// GetDynamicOtelGrpcClientStatsHandler returns the singleton instance of grpc client stats.Handler
func GetDynamicOtelGrpcClientStatsHandler() stats.Handler {
	return getDynamicClientHandler()
}

func NotifyTracerProviderUpdated() {
	serverhandler := getDynamicServerHandler()
	serverhandler.setHandler(buildServerStatsHandler())

	clientHandler := getDynamicClientHandler()
	clientHandler.setHandler(buildClientStatsHandler())
}

func getServerHandlerOpts() []otelgrpc.Option {
	return []otelgrpc.Option{
		otelgrpc.WithInterceptorFilter(filterFunc),
		otelgrpc.WithTracerProvider(otel.GetTracerProvider()),
		// Order matters: the W3C propagator runs first so a real traceparent always wins,
		// and clientRequestIDPropagator's "already have a span context" guard becomes
		// meaningful. With the previous order that guard could never fire, and the two
		// propagators only happened to compose correctly because the later one overwrote
		// the earlier one's span context.
		otelgrpc.WithPropagators(propagation.NewCompositeTextMapPropagator(
			otel.GetTextMapPropagator(),
			clientRequestIDPropagator{},
		)),
	}
}

func (h *dynamicOtelGrpcStatsHandler) getHandler() stats.Handler {
	ptr := h.handler.Load()
	if ptr == nil {
		return nil
	}
	return *ptr
}

func (h *dynamicOtelGrpcStatsHandler) setHandler(handler stats.Handler) {
	h.handler.Store(&handler)
}

// TagRPC can attach some information to the given context.
// The context used for the rest lifetime of the RPC will be derived from
// the returned context.
func (h *dynamicOtelGrpcStatsHandler) TagRPC(ctx context.Context, info *stats.RPCTagInfo) context.Context {
	handler := h.getHandler()
	if handler == nil {
		return ctx
	}

	return handler.TagRPC(ctx, info)
}

// HandleRPC processes the RPC stats.
func (h *dynamicOtelGrpcStatsHandler) HandleRPC(ctx context.Context, stats stats.RPCStats) {
	handler := h.getHandler()
	if handler == nil {
		return
	}

	handler.HandleRPC(ctx, stats)
}

// TagConn can attach some information to the given context.
// The returned context will be used for stats handling.
// For conn stats handling, the context used in HandleConn for this
// connection will be derived from the context returned.
// For RPC stats handling,
//   - On server side, the context used in HandleRPC for all RPCs on this
//
// connection will be derived from the context returned.
//   - On client side, the context is not derived from the context returned.
func (h *dynamicOtelGrpcStatsHandler) TagConn(ctx context.Context, tagInfo *stats.ConnTagInfo) context.Context {
	handler := h.getHandler()
	if handler == nil {
		return ctx
	}

	return handler.TagConn(ctx, tagInfo)
}

// HandleConn processes the Conn stats.
func (h *dynamicOtelGrpcStatsHandler) HandleConn(ctx context.Context, stats stats.ConnStats) {
	handler := h.getHandler()
	if handler == nil {
		return
	}

	handler.HandleConn(ctx, stats)
}
