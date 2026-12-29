// Causal Boolean mask for DirectML MultiheadAttention: M[i, j] = (j <= pos0 + i) for i < rows, j < cols, and with a
// sliding window only the last `window` of those keys (window 0: all of them); int32, row-major.
// 256 threads x 4 elements per group; 2-D grid (groups_x per row of groups).
// Constants: rows, cols (a multiple of 4), pos0, groups_x, window. Bindings: u0 = M.
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint cols;
    uint pos0;
    uint groups_x;
    uint window;
};

RWByteAddressBuffer M : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint e = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (e >= rows * cols)
    {
        return;
    }
    uint i = e / cols;
    uint j = e - i * cols;
    uint last = pos0 + i;
    uint first = window > 0u && last + 1u > window ? last + 1u - window : 0u;
    uint4 key = j + uint4(0, 1, 2, 3);
    uint4 v = uint4(and(key >= first, key <= last));
    M.Store4(e * 4u, v);
}
