/**
 * @template T
 * @typedef {function(): T} SyncIO<T>
 */

/**
 * @template L
 * @template R
 * @typedef {{type:"Left", error:L} | {type:"Right", value:R}} Either<L,R>
 */

/**
 * @template L
 * @template R
 * @param {R} right
 * @returns {Either<L,R>}
 */
export const ok = (right) => Object.freeze({ type: "Right", value: right });

/**
 * @template L
 * @template R
 * @param {L} left
 * @returns {Either<L,R>}
 */
export const err = (left) => Object.freeze({ type: "Left", error: left });

/** @typedef {Uint8Array<ArrayBuffer>} Bytes */

/** @typedef {function(): SyncIO<Either<Error, Bytes?>>} SyncReadIO */

/** @typedef {function(Bytes): SyncIO<Either<Error, number>>} SyncWriteIO */

/** @type {function(Bytes): number?} */
export const stdin2buf = (buf) => Deno.stdin.readSync(buf);

/** @type {function(Bytes): number} */
export const buf2stdout = (buf) => Deno.stdout.writeSync(buf);

/** @type {SyncWriteIO} */
export const syncWriterStdout = (buf) => () => {
  try {
    const n = buf2stdout(buf);
    return ok(n);
  } catch {
    return err(new Error("unable to write the buf"));
  }
};

/** @type {function(Bytes): SyncReadIO} */
export const syncReadFullStdinNew = (buf) => () => () => {
  try {
    let tot = 0;
    while (true) {
      /** @type {boolean} */
      const nonFull = tot < buf.length;

      /** @type {boolean} */
      const full = !nonFull;

      if (full) return ok(buf);

      /** @type {number?} */
      const onum = stdin2buf(buf.subarray(tot));

      if (null === onum) {
        return tot === buf.length ? ok(buf) : ok(null);
      }

      /** @type {number?} */
      const num = onum;

      tot += num;
    }
  } catch {
    return err(new Error("unable to read bytes from stdin"));
  }
};

/** @type {SyncWriteIO} */
export const syncWriterFullStdout = (buf) => () => {
  try {
    let tot = 0;
    while (true) {
      /** @type {boolean} */
      const nonFull = tot < buf.length;

      /** @type {boolean} */
      const full = !nonFull;

      if (full) return ok(tot);

      /** @type {SyncIO<Either<Error, number>>} */
      const ienum = syncWriterStdout(buf.subarray(tot));

      /** @type {Either<Error, number>} */
      const rnum = ienum();

      if ("Left" === rnum.type) return err(rnum.error);

      /** @type {number} */
      const num = rnum.value;

      tot += num;
    }
  } catch {
    return err(new Error("unable to write the buf"));
  }
};

/**
 * @typedef {object} GpuContext
 * @property {GPUDevice} device
 * @property {GPUComputePipeline} pipeline
 * @property {GPUBuffer} ibuf Input Buffer(js->gpu)
 * @property {GPUBuffer} obuf Output Buffer(gpu->gpu)
 * @property {GPUBuffer} rbuf Map Buffer(gpu->js)
 * @property {GPUBindGroup} bgroup
 * @property {boolean} bufMapd
 * @property {number} isize The size of the input buffer
 */

/**
 * @typedef {object} GpuConfig
 * @property {string} shaderCode
 * @property {number} isize The size of the input buffer
 */

/**
 * @template T
 * @typedef {function(): Promise<T>} IO<T>
 */

/** @type {function(GpuConfig): IO<GpuContext>} */
export const gpuInit = (cfg) => () =>
  Promise.resolve().then(async (_) => {
    /** @type {GPUAdapter?} */
    const oadapter = await navigator.gpu.requestAdapter();

    if (null === oadapter) return Promise.reject(new Error("no adapter found"));

    /** @type {GPUAdapter} */
    const adapter = oadapter;

    /** @type {GPUDevice} */
    const device = await adapter.requestDevice();

    /** @type {GPUShaderModule} */
    const smod = device.createShaderModule({ code: cfg.shaderCode });

    /** @type {Promise<GPUCompilationInfo>} */
    const pcinfo = smod.getCompilationInfo();

    /** @type {GPUCompilationInfo} */
    const cinfo = await pcinfo;

    for (const msg of cinfo.messages) {
      console.error(`shader error at line ${msg.lineNum}`);
      console.error(msg.message);
    }

    /** @type {GPUComputePipeline} */
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: smod, entryPoint: "main" },
    });

    const osize = cfg.isize >> 1;

    /** @type {GPUBuffer} */
    const ibuf = device.createBuffer({
      size: cfg.isize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    /** @type {GPUBuffer} */
    const obuf = device.createBuffer({
      size: osize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

    /** @type {GPUBuffer} */
    const rbuf = device.createBuffer({
      size: osize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    /** @type {GPUBindGroup} */
    const bgroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ibuf } },
        { binding: 1, resource: { buffer: obuf } },
      ],
    });

    return Promise.resolve({
      device,
      pipeline,
      ibuf,
      obuf,
      rbuf,
      bgroup,
      bufMapd: false,
      isize: cfg.isize,
    });
  });

/** @type {function(GPUBuffer): IO<void>} */
const unmapTryOrIgnore = (buf) => () =>
  Promise.resolve().then((_) => {
    return Promise.resolve().then((_) => {
      buf.unmap();
    })
      .catch((_) => {});
  });

/** @type {function(GPUBuffer): IO<void>} */
const dtorTryOrIgnore = (buf) => () =>
  Promise.resolve().then((_) => {
    return Promise.resolve().then((_) => {
      buf.destroy();
    })
      .catch((_) => {});
  });

/** @type {function(GPUDevice): IO<void>} */
const waitTryOrIgnore = (dev) => () =>
  Promise.resolve().then((_) => {
    return dev.queue.onSubmittedWorkDone()
      .catch((_) => {});
  });

/** @type {function(GpuContext): IO<void>} */
export const gpuDone = (ctx) => () =>
  Promise.resolve().then(async (_) => {
    if (ctx.bufMapd) await unmapTryOrIgnore(ctx.rbuf)();

    const bufs = [
      ctx.ibuf,
      ctx.obuf,
      ctx.rbuf,
    ];

    for (const buf of bufs) {
      if (null === buf) continue;

      await dtorTryOrIgnore(buf)();
    }

    if (null === ctx.device) return;

    return waitTryOrIgnore(ctx.device)()
      .then((_) => {
        ctx.device.destroy();
      })
      .catch((_) => {});
  });

/** @type {function(GpuContext): function(Bytes): IO<void>} */
export const copyReals = (ctx) => (buf) => () =>
  Promise.resolve().then((_) => {
    const {
      device,
      ibuf,
    } = ctx;

    device.queue.writeBuffer(ibuf, 0, buf);

    return Promise.resolve();
  });

/** @type {function(GpuContext): IO<void>} */
export const real2bfloat16to_stdout = (ctx) => () =>
  Promise.resolve().then(async (_) => {
    const {
      device,
      pipeline,
      obuf,
      rbuf,
      bgroup,
    } = ctx;

    const wx = 1 << 15;

    /** @type {number} */
    const isize = ctx.isize;

    const osize = isize >> 1;

    /** @type {GPUCommandEncoder} */
    const enc = device.createCommandEncoder();

    /** @type {GPUComputePassEncoder} */
    const pass = enc.beginComputePass();

    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bgroup);

    pass.dispatchWorkgroups(wx);
    pass.end();

    enc.copyBufferToBuffer(obuf, 0, rbuf, 0, osize);

    device.queue.submit([enc.finish()]);

    await rbuf.mapAsync(GPUMapMode.READ);
    ctx.bufMapd = true;

    try {
      /** @type {Bytes} */
      const oview = new Uint8Array(rbuf.getMappedRange());

      /** @type {SyncIO<Either<Error, number>>} */
      const irslt = syncWriterFullStdout(oview);

      /** @type {Either<Error, number>} */
      const rslt = irslt();

      if ("Left" === rslt.type) return Promise.reject(new Error("write error"));
    } catch (e) {
      console.error(e);
    } finally {
      ctx.rbuf.unmap();
      ctx.bufMapd = false;
    }

    return Promise.resolve();
  });

/** @type {function(GpuContext): IO<void>} */
export const stdin2bufs2converted2stdout = (ctx) => () =>
  Promise.resolve().then(async (_) => {
    /** @type {Bytes} */
    const buf = new Uint8Array(1 << 27);

    while (true) {
      /** @type {function(): SyncIO<Either<Error, Bytes?>>} */
      const sri = syncReadFullStdinNew(buf);

      /** @type {SyncIO<Either<Error, Bytes?>>} */
      const irslt = sri();

      /** @type {Either<Error, Bytes?>} */
      const rslt = irslt();

      if ("Left" === rslt.type) return Promise.reject(rslt.error);

      /** @type {Bytes?} */
      const obytes = rslt.value;

      if (null === obytes) return Promise.resolve();

      /** @type {Bytes} */
      const idat = obytes;

      /** @type {IO<void>} */
      const icopied = copyReals(ctx)(idat);
      /** @type {Promise<void>} */
      const pcopied = icopied();
      await pcopied;

      /** @type {IO<void>} */
      const iwrote = real2bfloat16to_stdout(ctx);
      /** @type {Promise<void>} */
      const pwrote = iwrote();
      await pwrote;
    }
  });
