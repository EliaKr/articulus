#pragma once

#include <articulus/config.hpp>

namespace articulus::detail::algorithm_core
{

    // Writes the support of `frames` to `support`, which must hold `body_count` entries and is also
    // used as scratch, and returns its size. `parent` and `frame_parent` give a body's parent and a
    // frame's parent body.
    template <class ParentOf, class FrameParentOf>
    ARTICULUS_HD int frame_support(const int* frames, int frame_count, int body_count,
        const ParentOf& parent, const FrameParentOf& frame_parent, int* support)
    {
        for (int body = 0; body < body_count; ++body) {
            support[body] = 0;
        }
        for (int index = 0; index < frame_count; ++index) {
            for (int body = frame_parent(frames[index]); body >= 0 && support[body] == 0;
                body = parent(body)) {
                support[body] = 1;
            }
        }
        int count = 0;
        for (int body = 0; body < body_count; ++body) {
            if (support[body] != 0) {
                support[count++] = body;
            }
        }
        return count;
    }

    template <class ParentOf, class FrameParentOf>
    ARTICULUS_HD inline void build_frame_chains(const int* frames, int frame_count,
        const ParentOf& parent, const FrameParentOf& frame_parent, int* chain_offsets,
        int* chain_bodies)
    {
        int offset = 0;
        for (int index = 0; index < frame_count; ++index) {
            chain_offsets[index] = offset;
            const int start = offset;
            for (int body = frame_parent(frames[index]); body >= 0; body = parent(body)) {
                chain_bodies[offset++] = body;
            }
            for (int lo = start, hi = offset - 1; lo < hi; ++lo, --hi) {
                const int tmp = chain_bodies[lo];
                chain_bodies[lo] = chain_bodies[hi];
                chain_bodies[hi] = tmp;
            }
        }
        chain_offsets[frame_count] = offset;
    }

    template <class ParentOf>
    ARTICULUS_HD inline int build_body_support(const int* bodies, int body_target_count,
        int body_count, const ParentOf& parent, int* support)
    {
        return frame_support(
            bodies, body_target_count, body_count, parent, [](int body) { return body; }, support);
    }

    template <class ParentOf>
    ARTICULUS_HD inline void build_body_chains(const int* bodies, int body_target_count,
        const ParentOf& parent, int* chain_offsets, int* chain_bodies)
    {
        build_frame_chains(
            bodies, body_target_count, parent, [](int body) { return body; }, chain_offsets,
            chain_bodies);
    }

    template <class Context>
    ARTICULUS_HD void compute_support_transforms(
        Context& context, const int* support, int support_count)
    {
        for (int index = 0; index < support_count; ++index) {
            context.xup(support[index]) = context.compose_joint_transform(support[index]);
        }
    }

} // namespace articulus::detail::algorithm_core
