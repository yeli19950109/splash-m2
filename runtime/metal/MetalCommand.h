#pragma once

#import <Metal/Metal.h>

// One submission on a Metal 4 queue. The ticket, host steps and watchdog
// share its result, independent of when the queue reuses its encoding storage.
@class SplashMetalCommand;
using MetalCommand = SplashMetalCommand *;
using MetalCompletion = void (^)(MetalCommand);

@interface SplashMetalQueue : NSObject
- (instancetype)initWithDevice:(id<MTLDevice>)device;
- (MetalCommand)commandBuffer;
@end

@interface SplashMetalCommand : NSObject
@property (readonly) BOOL hasWork;
@property (readonly) MTLCommandBufferStatus status;
@property (readonly) NSError *error;
@property (readonly) CFTimeInterval GPUStartTime;
@property (readonly) CFTimeInterval GPUEndTime;
@property (readonly) id<MTL4ArgumentTable> arguments;
@property (readonly) id<MTLResidencySet> resources;
- (id<MTL4ComputeCommandEncoder>)computeCommandEncoder;
- (void)setBytes:(const void *)data length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)addCompletedHandler:(MetalCompletion)handler;
- (void)enqueue;
- (void)commit;
- (void)waitUntilCompleted;
@end
