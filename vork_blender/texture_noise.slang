// SPDX-License-Identifier: GPL-3.0-or-later
// Bob Jenkins' public-domain lookup3 finalizer, for three integer coordinates.
uint latticeStep(uint a, uint b, uint shift) {
    return (a ^ b) - ((b << shift) | (b >> (32u - shift)));
}
uint finalizeLattice(uint3 seed) {
    uint z = latticeStep(seed.z, seed.y, 14u);
    uint x = latticeStep(seed.x, z, 11u);
    uint y = latticeStep(seed.y, x, 25u);
    z = latticeStep(z, y, 16u);
    x = latticeStep(x, z, 4u);
    y = latticeStep(y, x, 14u);
    return latticeStep(z, y, 24u);
}

// Improved Perlin noise. Each lattice vertex contributes the projection
// onto one of the edge directions, weighted by a separable quintic kernel.
float gradientField(float3 p) {
    int3 base = int3(floor(p));
    float3 f = frac(p);
    float3 fade = f*f*f*(10. + f*(6.*f - 15.));
    float sum = 0.;
    for (int i = 0; i < 8; ++i) {
        int3 corner = int3(i & 1, (i >> 1) & 1, i >> 2);
        uint g = finalizeLattice(uint3(base + corner) + 0xdeadbf08u) & 15u;
        float3 d = f - float3(corner);
        float u = g < 8u ? d.x : d.y;
        float v = g < 4u ? d.y : ((g == 12u || g == 14u) ? d.x : d.z);
        float3 w = lerp(1. - fade, fade, float3(corner));
        sum += w.x*w.y*w.z * (((g & 1u) == 0u ? u : -u) + ((g & 2u) == 0u ? v : -v));
    }
    return .982 * sum;
}

float fractalAt(float3 p, NoiseOptions opt) {
    float detail = clamp(opt.detail, 0., 15.);
    float amplitude = 1.;
    float mass = 0.;
    float sum = 0.;
    for (int octave = 0; octave <= int(detail); ++octave) {
        sum += amplitude * gradientField(p);
        mass += amplitude;
        amplitude *= max(0., opt.roughness);
        p *= opt.lacunarity;
    }
    float value = opt.normalize ? sum/mass : sum;
    if (frac(detail) > 0.) {
        float next = sum + amplitude * gradientField(p);
        value = lerp(value, opt.normalize ? next/(mass+amplitude) : next, frac(detail));
    }
    return opt.normalize ? .5 + .5*value : value;
}

// Displace each channel into an independent part of the same field.
// The first three offsets drive distortion, the next two green and blue.
float3 channelOffset(float seed) {
    float3 result;
    for (int i = 0; i < 3; ++i) {
        uint3 key = uint3(asuint(seed), asuint(float(i)), 0u) + 0xdeadbf04u;
        result[i] = 100. + 100. * (float(finalizeLattice(key)) / 4294967295.);
    }
    return result;
}
float3 noisePoint(float3 point, NoiseOptions opt) {
    float3 p = point * opt.scale;
    if (opt.distortion == 0.) return p;
    return p + opt.distortion * float3(
        gradientField(p + channelOffset(0.)),
        gradientField(p + channelOffset(1.)),
        gradientField(p + channelOffset(2.)));
}
float textureFbm(float3 point, NoiseOptions opt) {
    return fractalAt(noisePoint(point, opt), opt);
}
float3 textureFbmColor(float3 point, NoiseOptions opt) {
    float3 p = noisePoint(point, opt);
    return float3(fractalAt(p, opt), fractalAt(p + channelOffset(3.), opt),
                  fractalAt(p + channelOffset(4.), opt));
}

// Wave's coordinate bias prevents samples on an integer cell boundary
// from flipping sides as the point is transformed.
float textureWave(float3 point, WaveOptions opt) {
    float3 p = (point * opt.scale + 1e-6) * .999999;
    if (opt.distortion != 0.) {
        NoiseOptions fractal = NoiseOptions();
        fractal.scale = opt.detail_scale;
        fractal.detail = opt.detail;
        fractal.roughness = opt.detail_roughness;
        fractal.normalize = true;
        opt.phase_offset += opt.distortion * (2. * fractalAt(p * fractal.scale, fractal) - 1.);
        opt.distortion = 0.;
    }
    if (int(opt.type) == int(WaveType.Bands) && int(opt.direction) == int(WaveDirection.Diagonal))
        p *= .5;
    opt.scale = 1.;
    return wave(p, opt);
}
