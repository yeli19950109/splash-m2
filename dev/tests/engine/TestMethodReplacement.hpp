#pragma once

// Tests use these method replacements to observe and steer Metal objects
// and record the residency sets of queues and command buffers. Objective-C++ only.

#include "TestChecks.hpp"

#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace splash::test {

// Replaces a method of the class of `object`, every object's of that class,
// while it lives.
class MethodReplacement final {
public:
    MethodReplacement(id object, SEL selector, IMP replacement)
        : MethodReplacement(object_getClass(object), selector, replacement) {}
    MethodReplacement(Class cls, SEL selector, IMP replacement)
        : method_(class_getInstanceMethod(cls, selector)) {
        require(method_ != nullptr, "replacement method is missing");
        original = method_setImplementation(method_, replacement);
    }
    ~MethodReplacement() { method_setImplementation(method_, original); }
    MethodReplacement(const MethodReplacement &) = delete;
    MethodReplacement &operator=(const MethodReplacement &) = delete;

    IMP original = nullptr;

private:
    Method method_ = nullptr;
};

// Records the residency sets added to command queues while it lives: Metal
// offers no way to read a queue's sets back. Arm it before the backend it
// observes.
class QueueSets final {
public:
    QueueSets() {
        original = replacement_.original;
        added.clear();
    }

    // Whether a set added holds the buffer labeled `label`.
    [[nodiscard]] bool holds(NSString *label) const {
        for (id<MTLResidencySet> set : added)
            for (id<MTLAllocation> allocation in set.allAllocations)
                if ([((id<MTLBuffer>)allocation).label isEqualToString:label]) return true;
        return false;
    }

    static inline std::vector<id<MTLResidencySet>> added;

private:
    static inline IMP original = nullptr;

    static void recordAdd(id queue, SEL selector, id<MTLResidencySet> set) {
        added.push_back(set);
        reinterpret_cast<void (*)(id, SEL, id)>(original)(queue, selector, set);
    }

    id<MTL4CommandQueue> queue_ = [MTLCreateSystemDefaultDevice() newMTL4CommandQueue];
    MethodReplacement replacement_{queue_, @selector(addResidencySet:), reinterpret_cast<IMP>(recordAdd)};
};

// Snapshot the labels when a command buffer takes its residency set. The
// backend may reuse the set after completion. Observe just the submitting
// thread so that the heartbeat's own command cannot enter the record.
class CommandUses final {
public:
    struct Use {
        std::vector<std::string> labels;

        [[nodiscard]] size_t count(std::string_view label) const {
            return std::ranges::count(labels, label);
        }
    };

    CommandUses() {
        original = replacement_.original;
        current = this;
    }
    ~CommandUses() { current = nullptr; }

    [[nodiscard]] size_t count(std::string_view label) const {
        size_t result = 0;
        for (const Use &use : uses) result += use.count(label);
        return result;
    }

    std::vector<Use> uses;

private:
    static inline thread_local CommandUses *current = nullptr;
    static inline IMP original = nullptr;

    static void recordUse(id command, SEL selector, id<MTLResidencySet> set) {
        if (current) @autoreleasepool {
            Use &use = current->uses.emplace_back();
            for (id<MTLAllocation> allocation in set.allAllocations) {
                NSString *label = ((id<MTLBuffer>)allocation).label;
                use.labels.emplace_back(label ? label.UTF8String : "");
            }
        }
        reinterpret_cast<void (*)(id, SEL, id)>(original)(command, selector, set);
    }

    MethodReplacement replacement_{[MTLCreateSystemDefaultDevice() newCommandBuffer], @selector(useResidencySet:),
                                   reinterpret_cast<IMP>(recordUse)};
};

} // namespace splash::test
