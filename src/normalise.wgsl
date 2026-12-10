// Single-pass backdrop normaliser (`CORE-001` §"Backdrop").
//
// 1. Samples raw capture texture (`Bgra8UnormSrgb` / `Rgba8UnormSrgb`) with bilinear filtering
//    and the capture's inverse UV affine transform (0/90/180/270 CCW rotation + `flip_y`).
// 2. Forces alpha = 1.0 (XRGB/XBGR X byte is undefined).
// 3. Optionally composites `BaseTint` rounded-rect SDF in sRGB-encoded space
//    (linear -> sRGB -> mix -> linear) matching compositor blending of `solid` panels (B1, Acc 17).

struct NormaliseUniforms {
    // Row 0 of inverse UV affine transform: (m00, m01, tx, _pad)
    uv_x: vec4<f32>,
    // Row 1 of inverse UV affine transform: (m10, m11, ty, _pad)
    uv_y: vec4<f32>,
    // BaseTint logical rect: (x, y, width, height)
    tint_rect: vec4<f32>,
    // BaseTint sRGB colour: (r, g, b, a)
    tint_color: vec4<f32>,
    // (tint_radius, scale, tint_enabled, _pad)
    params: vec4<f32>,
}

@group(0) @binding(0)
var raw_tex: texture_2d<f32>;

@group(0) @binding(1)
var raw_sampler: sampler;

@group(0) @binding(2)
var<uniform> u: NormaliseUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_full(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    out.uv = vec2<f32>(x, y);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if x <= 0.0031308 {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if x <= 0.04045 {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(rgb.r),
        srgb_to_linear_channel(rgb.g),
        srgb_to_linear_channel(rgb.b),
    );
}

fn rounded_rect_sdf(p: vec2<f32>, rect: vec4<f32>, radius: f32) -> f32 {
    let half_size = 0.5 * max(rect.zw, vec2<f32>(0.0));
    let center = rect.xy + half_size;
    let r = clamp(radius, 0.0, min(half_size.x, half_size.y));
    let q = abs(p - center) - (half_size - vec2<f32>(r, r));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_normalise(in: VsOut) -> @location(0) vec4<f32> {
    let src_uv = vec2<f32>(
        u.uv_x.x * in.uv.x + u.uv_x.y * in.uv.y + u.uv_x.z,
        u.uv_y.x * in.uv.x + u.uv_y.y * in.uv.y + u.uv_y.z,
    );
    let bg_lin = textureSample(raw_tex, raw_sampler, src_uv).rgb;

    if u.params.z < 0.5 {
        return vec4<f32>(bg_lin, 1.0);
    }

    let scale = max(u.params.y, 1e-4);
    let p_logical = in.pos.xy / scale;
    let sdf = rounded_rect_sdf(p_logical, u.tint_rect, u.params.x);
    let aa = 0.5 / scale;
    let coverage = smoothstep(aa, -aa, sdf);
    let alpha = clamp(u.tint_color.a * coverage, 0.0, 1.0);

    let bg_srgb = linear_to_srgb(bg_lin);
    let out_srgb = mix(bg_srgb, u.tint_color.rgb, alpha);
    let out_lin = srgb_to_linear(out_srgb);
    return vec4<f32>(out_lin, 1.0);
}
