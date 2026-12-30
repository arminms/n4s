#include <n4s/gpu/coordinate_view.hpp>
#include <n4s/transform.hpp>

int main()
{   n4s::coords2<float> points(1, {1, 2});
    const auto matrix = n4s::mat3<float>::translation(3, 4);
    n4s::transform(matrix, points, points);
    return points.x()[0] == 4 && points.y()[0] == 6 ? 0 : 1;
}
