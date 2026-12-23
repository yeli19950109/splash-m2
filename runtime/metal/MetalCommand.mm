#import "MetalCommand.h"
#include "MetalBackend.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace {
// An allocator is exclusive from beginCommandBuffer through GPU feedback.
// Keep a bounded number warm; hundreds of buffers can be pending at a host
// step, but only a few are needed on the ordinary decode path.
struct Storage {
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> buffer;
    id<MTL4ArgumentTable> arguments;
    id<MTLResidencySet> resources;
    id<MTLBuffer> constants;
    NSUInteger used = 0;

    explicit Storage(id<MTLDevice> device) {
        allocator = [device newCommandAllocator];
        buffer = [device newCommandBuffer];
        MTL4ArgumentTableDescriptor *descriptor = [MTL4ArgumentTableDescriptor new];
        descriptor.maxBufferBindCount = 31;
        descriptor.initializeBindings = YES;
        arguments = [device newArgumentTableWithDescriptor:descriptor error:nil];
        resources = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    }
};

struct Event {
    id<MTLEvent> event;
    uint64_t value;
};
} // namespace

@interface SplashMetalCommand () {
    @package
    std::atomic<MTLCommandBufferStatus> _status;
}
- (instancetype)initWithQueue:(SplashMetalQueue *)queue storage:(std::unique_ptr<Storage>)storage;
- (BOOL)hasWait;
- (void)submitTo:(id<MTL4CommandQueue>)queue;
@end

@implementation SplashMetalQueue {
    id<MTL4CommandQueue> _queue;
    std::mutex _poolMutex;
    std::vector<std::unique_ptr<Storage>> _pool;
    std::mutex _order;
    std::deque<MetalCommand> _reserved;
    size_t _inFlight;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    if ((self = [super init])) {
        _queue = [device newMTL4CommandQueue];
        if (!_queue) return nil;
        _pool.reserve(8);
    }
    return self;
}

- (MetalCommand)commandBuffer {
    std::unique_ptr<Storage> storage;
    {
        std::lock_guard lock(_poolMutex);
        if (!_pool.empty()) {
            storage = std::move(_pool.back());
            _pool.pop_back();
        }
    }
    if (!storage) storage = std::make_unique<Storage>(_queue.device);
    if (!storage->allocator || !storage->buffer || !storage->arguments || !storage->resources) return nil;
    return [[SplashMetalCommand alloc] initWithQueue:self storage:std::move(storage)];
}

- (void)recycle:(std::unique_ptr<Storage>)storage {
    [storage->allocator reset];
    [storage->resources removeAllAllocations];
    [storage->resources commit];
    storage->used = 0;
    std::lock_guard lock(_poolMutex);
    if (_pool.size() < _pool.capacity()) _pool.push_back(std::move(storage));
}

// Reserve an entire host-step batch before its first commit. A continuation
// can then submit while the runner is between the final buffer and its tail,
// without overtaking that tail or blocking the submitting thread.
- (void)reserve:(MetalCommand)command {
    std::lock_guard lock(_order);
    _reserved.push_back(command);
    command->_status.store(MTLCommandBufferStatusEnqueued);
}

// A queue wait can hold up feedback for earlier commits on Apple8, even
// when the feedback itself must release the wait (a failed signal). Defer
// just these waits until earlier feedback has drained. Never block the CPU.
- (void)drain {
    while (!_reserved.empty()) {
        MetalCommand command = _reserved.front();
        if (command->_status.load() != MTLCommandBufferStatusCommitted ||
            (_inFlight && [command hasWait])) return;
        _reserved.pop_front();
        ++_inFlight;
        [command submitTo:_queue];
    }
}

- (void)commitCommand:(MetalCommand)command {
    std::lock_guard lock(_order);
    if (command->_status.load() == MTLCommandBufferStatusNotEnqueued) _reserved.push_back(command);
    command->_status.store(MTLCommandBufferStatusCommitted);
    [self drain];
}

- (void)didComplete {
    std::lock_guard lock(_order);
    --_inFlight;
    [self drain];
}
@end

@implementation SplashMetalCommand {
    SplashMetalQueue *_queue;
    std::unique_ptr<Storage> _storage;
    std::vector<Event> _waits;
    Event _signal;
    std::vector<MetalCompletion> _handlers;
    id<MTL4CommitFeedback> _feedback;
}

- (instancetype)initWithQueue:(SplashMetalQueue *)queue storage:(std::unique_ptr<Storage>)storage {
    if ((self = [super init])) {
        _queue = queue;
        _storage = std::move(storage);
        [_storage->buffer beginCommandBufferWithAllocator:_storage->allocator];
    }
    return self;
}

- (id<MTL4ArgumentTable>)arguments { return _storage->arguments; }
- (id<MTLResidencySet>)resources { return _storage->resources; }

- (id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    _hasWork = YES;
    id<MTL4ComputeCommandEncoder> encoder = [_storage->buffer computeCommandEncoder];
    [encoder barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
    [encoder setArgumentTable:_storage->arguments];
    return encoder;
}

// Argument tables snapshot addresses, not their contents. Copy each constant
// into distinct aligned storage. The residency set holds earlier chunks when
// the current chunk fills, and the pool reuses only the last one.
- (void)setBytes:(const void *)data length:(NSUInteger)length atIndex:(NSUInteger)index {
    Storage &s = *_storage;
    if (!s.constants || length > s.constants.length - s.used) {
        s.constants = [s.buffer.device newBufferWithLength:std::max<NSUInteger>(65536, length)
                                                  options:MTLResourceStorageModeShared];
        if (!s.constants) throw splash::metal::MetalBackendError("unable to allocate Metal command constants");
        s.used = 0;
    }
    if (!s.used) [s.resources addAllocation:s.constants];
    std::memcpy(static_cast<char *>(s.constants.contents) + s.used, data, length);
    [s.arguments setAddress:s.constants.gpuAddress + s.used atIndex:index];
    s.used += (length + 15) & ~NSUInteger{15};
}

- (BOOL)hasWait { return !_waits.empty(); }
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value { _waits.push_back({event, value}); }
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value { _signal = {event, value}; }
- (void)addCompletedHandler:(MetalCompletion)handler { _handlers.push_back([handler copy]); }
- (void)enqueue { [_queue reserve:self]; }
- (void)commit { [_queue commitCommand:self]; }

// Waits and signals are queue operations. Issue them only once the host
// runner releases this buffer and its place in the queue reaches the front.
- (void)submitTo:(id<MTL4CommandQueue>)queue {
    id<MTL4CommandBuffer> buffer = _storage->buffer;
    [_storage->resources commit];
    [buffer useResidencySet:_storage->resources];
    [buffer endCommandBuffer];
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        self->_feedback = feedback;
        [self->_queue recycle:std::move(self->_storage)];
        self->_status.store(feedback.error ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted);
        self->_status.notify_all();
        for (MetalCompletion handler : self->_handlers) handler(self);
        self->_handlers.clear();
        [self->_queue didComplete];
    }];
    for (const Event &wait : _waits) [queue waitForEvent:wait.event value:wait.value];
    [queue commit:&buffer count:1 options:options];
    if (_signal.event) [queue signalEvent:_signal.event value:_signal.value];
}

- (MTLCommandBufferStatus)status { return _status.load(); }
- (NSError *)error { return _feedback.error; }
- (CFTimeInterval)GPUStartTime { return _feedback.GPUStartTime; }
- (CFTimeInterval)GPUEndTime { return _feedback.GPUEndTime; }

- (void)waitUntilCompleted {
    for (auto status = _status.load(); status < MTLCommandBufferStatusCompleted; status = _status.load())
        _status.wait(status);
}
@end
