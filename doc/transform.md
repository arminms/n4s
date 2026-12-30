```c++
#include <n4s/transform.hpp>

n4s::coords3<float> pts(1000, {1, 2, 3});
auto m = n4s::mat4<float>::translation(1, 0, 0) * n4s::mat4<float>::rotation_z(0.5f);

pts = m * std::move(pts);      // rotates, then translates; reuses storage
n4s::transform(m, pts, pts);   // in place (the output can also be another container)
```
