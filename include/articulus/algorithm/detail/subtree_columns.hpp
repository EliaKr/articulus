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
    struct SubtreeColumns
    {
        std::vector<int> offset;
        std::vector<int> columns;
        std::vector<int> child_offset;
    };

    template <class T> SubtreeColumns build_subtree_columns(const Model<T>& model)
    {
        const int body_count = model.num_bodies();
        const ModelView<T> model_view = tree_view(model.view());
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
        return result;
    }

} // namespace articulus::detail
