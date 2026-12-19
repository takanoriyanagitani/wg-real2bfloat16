/** @import {Bytes} from "./real2bfloat16.mjs" */
/** @import {GpuConfig} from "./real2bfloat16.mjs" */
/** @import {GpuContext} from "./real2bfloat16.mjs" */
/** @import {IO} from "./real2bfloat16.mjs" */

import {
  gpuDone,
  gpuInit,
  stdin2bufs2converted2stdout,
} from "./real2bfloat16.mjs";

/** @type {string} */
const shader = `

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(32)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
){
  let stride: u32 = 1 << 20; // 32768 * 32
  let items: u32 = 1 << 25;  // 128 MiB / 4B

  var idx: u32 = gid.x; // 0..1048575

  // | loop | idx     | x ptr    | y ptr    | o ptr    |
  // | 0    | 0       | 0        | 1        | 0        |
  // | 0    | 1       | 2        | 3        | 1        |
  // | 0    | 2       | 4        | 5        | 2        |
  // ...
  // | 0    | 1048575 | 2097150  | 2097151  | 1048575  |
  // | 1    | 0       | 2097152  | 2097153  | 1048576  |
  // | 1    | 1       | 2097154  | 2097155  | 1048577  |
  // ...
  // | 15   | 0       | 31457280 | 31457281 | 15728640 |
  // ...
  // | 15   | 1048575 | 33554430 | 33554431 | 16777215 |

  for(var i=0u; i<16u; i++){
    let iptr: u32 = 2*(i*stride + idx);
    let optr: u32 = (i*stride) + idx;
    let x: f32 = input[iptr];
    let y: f32 = input[iptr+1];

    let bx: u32 = bitcast<u32>(x);
    let by: u32 = bitcast<u32>(y);

    let ex: u32 = 0xFFu & (bx >> 23u);
    let ey: u32 = 0xFFu & (by >> 23u);

    let fx: u32 = 0x7FFFu & bx;
    let fy: u32 = 0x7FFFu & by;

    let nx: u32 = 0x7FC0u;
    let ny: u32 = 0x7FC0u;

    let hx: u32 = bx >> 16u;
    let hy: u32 = by >> 16u;

    let cx: bool = (0xFFu == ex) && (0u != fx);
    let cy: bool = (0xFFu == ey) && (0u != fy);

    let rx: u32 = select(hx, nx, cx);
    let ry: u32 = select(hy, ny, cy);

    let out: u32 = (ry << 16) | rx;

    output[optr] = out;
  }
}

`;

/** @type {GpuConfig} */
const cfg = Object.freeze({
  shaderCode: shader,
  isize: 1 << 27,
});

const mainIO = () =>
  Promise.resolve().then((_) => {
    /** @type {Promise<GpuContext>} */
    const pctx = gpuInit(cfg)();
    return pctx;
  }).then((ctx) => {
    return Promise.resolve().then(async (_) => {
      /** @type {GPUDevice} */
      const dev = ctx.device;

      dev.addEventListener("uncapturederror", (ev) => {
        console.error(ev.error.message);
      });

      dev.lost.then(console.warn);

      /** @type {IO<void>} */
      const idone = stdin2bufs2converted2stdout(ctx);

      /** @type {Promise<void>} */
      const pdone = idone();

      await pdone;
    })
      .finally(() => {
        return gpuDone(ctx)();
      });
  });

mainIO()
  .catch(console.error);
