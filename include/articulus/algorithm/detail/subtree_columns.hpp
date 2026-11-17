#pragma once

#include <articulus/model/model.hpp>

#include <cstddef>
#include <vector>

namespace articulus::detail
{

    // Per body, the velocity coordinates of its whole subtree, CSR-style:
    // columns[offset[body] .. offset[body + 1]) with the body's own
    // coordinates first, followed by each child's block as one contiguous run
    // (child_offset[child] is where that run starts inside the parent's list).
    //
    // The inverse mass matrix's root-to-leaf pass carries one row of nv forces per body, read
    // only by the body's children: carry_slot[body] is the row it uses out of carry_slots, a row
    // being reused once the body's last child has read it (bodies come after their parents, so
    // a body's row is live from the body to its last child). A tree needs as many rows as it has
    // rows live at once: a chain two, a humanoid a handful, instead of one per body.
    struct SubtreeColumns
    {
        std::vector<int> offset;
        std::vector<int> columns;
        std::vector<int> child_offset;
        std::vector<int> carry_slot;
        int carry_slots { };
    };

    // The rows of the inverse mass matrix's root-to-leaf pass (SubtreeColumns::carry_slot): the
    // first free row for every body in turn, a body's row freed after its last child.
    inline void assign_carry_slots(const std::vector<int>& parent, SubtreeColumns& result)
    {
        const int body_count = static_cast<int>(parent.size());
        std::vector<int> last_child(static_cast<std::size_t>(body_count), -1);
        for (int body = 1; body < body_count; ++body) {
            last_child[static_cast<std::size_t>(parent[static_cast<std::size_t>(body)])] = body;
        }
        result.carry_slot.assign(static_cast<std::size_t>(body_count), -1);
        result.carry_slots = 0;
        std::vector<int> free_slots;
        std::vector<std::vector<int>> freed_after(static_cast<std::size_t>(body_count));
        for (int body = 0; body < body_count; ++body) {
            int slot;
            if (free_slots.empty()) {
                slot = result.carry_slots++;
            } else {
                slot = free_slots.back();
                free_slots.pop_back();
            }
            result.carry_slot[static_cast<std::size_t>(body)] = slot;
            // The parents whose last child this is no longer need their rows, nor does a leaf.
            for (const int done : freed_after[static_cast<std::size_t>(body)]) {
                free_slots.push_back(result.carry_slot[static_cast<std::size_t>(done)]);
            }
            const int last = last_child[static_cast<std::size_t>(body)];
            if (last < 0) {
                free_slots.push_back(slot);
            } else {
                freed_after[static_cast<std::size_t>(last)].push_back(body);
            }
        }
    }

    template <class T> SubtreeColumns build_subtree_columns(const Model<T>& model)
    {
        const int body_count = model.num_bodies();
        const ModelView<T> model_view = model.view();
        std::vector<std::vector<int>> children(static_cast<std::size_t>(body_count));
        for (int body = 1; body < body_count; ++body) {
            children[static_cast<std::size_t>(model.parent()[body])].push_back(body);
        }

        SubtreeColumns result;
        std::vector<std::vector<int>> subtree_columns(static_cast<std::size_t>(body_count));
        result.child_offset.assign(static_cast<std::size_t>(body_count), -1);
        for (int body = body_count - 1; body >= 0; --body) {
            const int velocity_index = model_view.v_index[body];
            const int dimension = model_view.joint_nv[body];
            auto& columns = subtree_columns[static_cast<std::size_t>(body)];
            if (velocity_index >= 0) {
                for (int column = 0; column < dimension; ++column) {
                    columns.push_back(velocity_index + column);
                }
            }
            for (const int child : children[static_cast<std::size_t>(body)]) {
                const auto& child_columns = subtree_columns[static_cast<std::size_t>(child)];
                result.child_offset[static_cast<std::size_t>(child)]
                    = static_cast<int>(columns.size());
                columns.insert(columns.end(), child_columns.begin(), child_columns.end());
            }
        }

        result.offset.assign(static_cast<std::size_t>(body_count) + 1, 0);
        for (int body = 0; body < body_count; ++body) {
            result.offset[static_cast<std::size_t>(body) + 1]
                = result.offset[static_cast<std::size_t>(body)]
                + static_cast<int>(subtree_columns[static_cast<std::size_t>(body)].size());
        }
        result.columns.reserve(static_cast<std::size_t>(result.offset.back()));
        for (const auto& columns : subtree_columns) {
            result.columns.insert(result.columns.end(), columns.begin(), columns.end());
        }
        assign_carry_slots(std::vector<int>(model.parent().begin(), model.parent().end()), result);
        return result;
    }

} // namespace articulus::detail
