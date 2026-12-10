// Bot server: logs N Mineflayer bots into the Paper server and lets Python
// step all of them with one WebSocket message (PLAN.md section 1).
//
//   node bot_server/index.js --bots 16
//
// Options (all optional): --bots 16 --host localhost --port 25565
//   --ws-port 8765 --version 1.21.4 --prefix bot_ --login-delay 300 --ticks 2
//
// Protocol: one JSON request -> one JSON reply, matched by "id".
//   {"id":1, "cmd":"info"}
//       -> {"id":1, "ok":true, "names":[...], "ready":[bool...], "ticks":2}
//   {"id":2, "cmd":"wait_ready", "n":16, "timeout":120}
//       -> {"ok":true, "names":[first n names]}       once bots 0..n-1 are in the world
//   {"id":3, "cmd":"reset", "bots":[{"id":0, "pos":[x,y,z], "yaw":deg, "box":[x0,z0,x1,z1]}, ...]}
//       -> {"ok":true, "states":[state, ...]}          teleported, settled, controls cleared
//   {"id":4, "cmd":"step", "bots":[{"id":0, "forward":b, "sprint":b, "jump":b, "yaw":deg}, ...]}
//       -> {"ok":true, "ticks":[[state_tick1, state_tick2], ...]}   one list per bot
//
// state = {pos:[x,y,z], vel:[x,y,z], on_ground, alive, spawns}
// Positions are world coordinates; velocity is blocks/tick. Yaw is in DEGREES,
// VANILLA convention (0 = +z, 90 = -x), the same as Python's spec.py; the
// conversion to Mineflayer's radians happens only in this file.
// Jump is pressed on the first tick of a step only (like the mock env).
// Bots must be op (Python does this over RCON) because reset uses /tp.

const mineflayer = require('mineflayer')
const { WebSocketServer } = require('ws')

// ------------------------------------------------------------------ yaw
const TAU = 2 * Math.PI
const mod = (a, n) => ((a % n) + n) % n
// vanilla degrees -> mineflayer radians (same formula as mineflayer/lib/conversions.js)
const mfYaw = (deg) => mod(Math.PI - (deg * Math.PI) / 180, TAU)
// mineflayer radians -> vanilla degrees in [0, 360)
const vanillaYaw = (rad) => mod(180 - (rad * 180) / Math.PI, 360)

// ----------------------------------------------------------------- args
function parseArgs (argv) {
  const opts = {
    bots: 16,
    host: 'localhost',
    port: 25565,
    wsPort: 8765,
    version: '1.21.4',
    prefix: 'bot_',
    loginDelay: 300,
    ticks: 2
  }
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, '').replace(/-([a-z])/g, (_, c) => c.toUpperCase())
    if (!(key in opts)) throw new Error(`unknown option ${argv[i]}`)
    opts[key] = typeof opts[key] === 'number' ? Number(argv[i + 1]) : argv[i + 1]
  }
  return opts
}

// -------------------------------------------------------------- helpers
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function withTimeout (promise, ms, what) {
  let timer
  return Promise.race([
    promise,
    new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(new Error(`timeout: ${what}`)), ms)
    })
  ]).finally(() => clearTimeout(timer))
}

function onceEvent (bot, event) {
  return new Promise((resolve) => bot.once(event, resolve))
}

// Wait for n physics ticks; onTick(k) runs right after tick k is simulated.
function waitTicks (bot, n, onTick) {
  return new Promise((resolve) => {
    let k = 0
    const listener = () => {
      k++
      if (onTick) onTick(k)
      if (k >= n) {
        bot.removeListener('physicsTick', listener)
        resolve()
      }
    }
    bot.on('physicsTick', listener)
  })
}

// ------------------------------------------------------------ bot slots
class BotSlot {
  constructor (index, opts) {
    this.index = index
    this.opts = opts
    this.name = `${opts.prefix}${index}`
    this.bot = null
    this.ready = false
    this.spawns = 0
    this.spawnWaiters = []
    this.closing = false
    this.resetting = false
    this.corrections = 0
  }

  connect () {
    const { host, port, version } = this.opts
    const bot = mineflayer.createBot({ host, port, version, username: this.name, auth: 'offline', hideErrors: true })
    this.bot = bot
    this.ready = false
    bot.on('spawn', () => {
      this.spawns++
      this.ready = true
      const waiters = this.spawnWaiters
      this.spawnWaiters = []
      waiters.forEach((w) => w())
    })
    bot.on('death', () => { this.ready = false })
    // log server-side position corrections that are not our own /tp
    bot.on('forcedMove', () => {
      if (!this.resetting && this.ready) {
        const p = bot.entity.position
        this.corrections++
        console.log(`[${this.name}] server moved the bot to ${p.x.toFixed(1)},${p.y.toFixed(1)},${p.z.toFixed(1)}`)
      }
    })
    bot.on('kicked', (reason) => console.log(`[${this.name}] kicked: ${JSON.stringify(reason)}`))
    bot.on('error', (err) => console.log(`[${this.name}] error: ${err.code || err.message}`))
    bot.on('end', (reason) => {
      this.ready = false
      if (this.bot !== bot || this.closing) return
      console.log(`[${this.name}] disconnected (${reason}), reconnecting in 3 s`)
      setTimeout(() => this.connect(), 3000)
    })
  }

  alive () {
    const b = this.bot
    return Boolean(this.ready && b && b.entity && b.entity.position && (b.health === undefined || b.health > 0))
  }

  waitSpawn (ms) {
    if (this.alive()) return Promise.resolve()
    return withTimeout(new Promise((resolve) => this.spawnWaiters.push(resolve)), ms, `${this.name} spawn`)
  }

  state () {
    const b = this.bot
    if (!this.alive()) return { pos: null, vel: null, on_ground: false, alive: false, spawns: this.spawns }
    const p = b.entity.position
    const v = b.entity.velocity
    return {
      pos: [p.x, p.y, p.z],
      vel: [v.x, v.y, v.z],
      on_ground: Boolean(b.entity.onGround),
      alive: true,
      spawns: this.spawns,
      corrections: this.corrections,
      yaw: vanillaYaw(b.entity.yaw)
    }
  }

  // Wait until every chunk column under box [x0,z0,x1,z1] (the course copy) and
  // the bot's own column have arrived. Only these matter: the bot never leaves its copy.
  async waitChunks (box, ms = 60000) {
    const bot = this.bot
    const p = bot.entity.position
    const [x0, z0, x1, z1] = box || [p.x, p.z, p.x, p.z]
    const need = [[p.x, p.z]]
    for (let x = Math.floor(x0 / 16) * 16; x <= x1; x += 16) {
      for (let z = Math.floor(z0 / 16) * 16; z <= z1; z += 16) need.push([x, z])
    }
    const loaded = () => need.every(([x, z]) => bot.world.getColumnAt({ x, y: 0, z }))
    const t0 = Date.now()
    while (!loaded()) {
      if (Date.now() - t0 > ms) throw new Error(`${this.name}: chunks around ${Math.round(p.x)},${Math.round(p.z)} did not arrive in ${ms / 1000}s`)
      await sleep(50)
    }
  }

  async reset (pos, yawDeg, box) {
    const [x, y, z] = pos
    let lastErr = null
    for (let attempt = 1; attempt <= 4; attempt++) {
      try {
        await this.waitSpawn(30000)
        const bot = this.bot
        const near = () => {
          const p = bot.entity.position
          return Math.abs(p.x - x) < 1 && Math.abs(p.z - z) < 1 && Math.abs(p.y - y) < 1.5
        }
        bot.clearControlStates()
        this.resetting = true
        // wait for OUR teleport: a respawn or server correction can also fire forcedMove
        const arrived = new Promise((resolve) => {
          const f = () => { if (near()) { bot.removeListener('forcedMove', f); resolve() } }
          bot.on('forcedMove', f)
          setTimeout(() => { bot.removeListener('forcedMove', f); resolve() }, 5000)
        })
        bot.chat(`/tp @s ${x} ${y} ${z} ${yawDeg} 0`)
        await arrived
        if (!near()) throw new Error('teleport did not arrive')
        bot.entity.velocity.set(0, 0, 0)
        bot.entity.yaw = mfYaw(yawDeg)
        bot.entity.pitch = 0
        await this.waitChunks(box, 10000)
        // settle onto the start block, and give a late server correction time to show up
        for (let i = 0; i < 20; i++) {
          await withTimeout(waitTicks(bot, 1), 2000, 'settle')
          if (i >= 1 && bot.entity.onGround) break
        }
        if (!near() || !bot.entity.onGround) throw new Error('not standing at the start after settling')
        this.resetting = false
        bot.entity.velocity.set(0, 0, 0)
        return this.state()
      } catch (err) {
        this.resetting = false
        lastErr = err
        const p = this.bot && this.bot.entity && this.bot.entity.position
        console.log(`[${this.name}] reset attempt ${attempt} failed (${err.message})` +
          (p ? ` at ${p.x.toFixed(1)},${p.y.toFixed(1)},${p.z.toFixed(1)}` : '') + '; retrying')
      }
    }
    throw new Error(`${this.name}: reset failed 4 times: ${lastErr && lastErr.message}`)
  }

  // park the bot on the spawn platform so it can't fall into the void while idle
  park () {
    if (this.alive()) {
      this.bot.clearControlStates()
      this.resetting = true // not a server correction, don't log it
      this.bot.chat('/tp @s 0.5 100 0.5')
      setTimeout(() => { this.resetting = false }, 2000)
    }
  }

  async step (a, ticks) {
    if (!this.alive()) return [this.state()]
    const bot = this.bot
    bot.entity.yaw = mfYaw(a.yaw) // sent to the server with the next position packet
    bot.entity.pitch = 0
    bot.setControlState('forward', Boolean(a.forward))
    bot.setControlState('sprint', Boolean(a.sprint))
    bot.setControlState('jump', Boolean(a.jump))
    const states = []
    try {
      await withTimeout(waitTicks(bot, ticks, (k) => {
        if (k === 1) bot.setControlState('jump', false)
        states.push(this.state())
      }), 2000 + 100 * ticks, `${this.name} step`)
    } catch (err) {
      // no physics ticks: chunk unloaded, dead or disconnected -> Python ends the episode
      console.log(`[${this.name}] ${err.message}`)
      states.push({ ...this.state(), alive: false, stalled: true })
    }
    return states
  }
}

// ------------------------------------------------------------------ main
async function main () {
  const opts = parseArgs(process.argv.slice(2))
  const slots = []
  for (let i = 0; i < opts.bots; i++) {
    const s = new BotSlot(i, opts)
    slots.push(s)
    s.connect()
    await sleep(opts.loginDelay)
  }

  const handlers = {
    info: async () => ({ names: slots.map((s) => s.name), ready: slots.map((s) => s.alive()), ticks: opts.ticks }),
    wait_ready: async (req) => {
      const n = req.n ?? slots.length
      if (n > slots.length) throw new Error(`asked for ${n} bots but the server runs ${slots.length} (--bots)`)
      const ms = 1000 * (req.timeout ?? 120)
      await Promise.all(slots.slice(0, n).map((s) => s.waitSpawn(ms)))
      return { names: slots.slice(0, n).map((s) => s.name) }
    },
    reset: async (req) => ({
      states: await Promise.all(req.bots.map((b) => slots[b.id].reset(b.pos, b.yaw, b.box)))
    }),
    step: async (req) => ({
      ticks: await Promise.all(req.bots.map((b) => slots[b.id].step(b, opts.ticks)))
    })
  }

  const wss = new WebSocketServer({ port: opts.wsPort })
  wss.on('connection', (ws) => {
    console.log('python client connected')
    ws.on('message', async (data) => {
      let req
      try {
        req = JSON.parse(data)
        const handler = handlers[req.cmd]
        if (!handler) throw new Error(`unknown cmd ${req.cmd}`)
        const out = await handler(req)
        ws.send(JSON.stringify({ id: req.id, ok: true, ...out }))
      } catch (err) {
        ws.send(JSON.stringify({ id: req && req.id, ok: false, error: err.message }))
      }
    })
    ws.on('close', () => {
      console.log('python client disconnected')
      slots.forEach((s) => s.park())
    })
  })
  console.log(`bot server: ${opts.bots} bots -> ${opts.host}:${opts.port} (${opts.version}), websocket on :${opts.wsPort}`)

  const shutdown = () => {
    slots.forEach((s) => { s.closing = true; if (s.bot) s.bot.quit() })
    setTimeout(() => process.exit(0), 500)
  }
  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
}

if (require.main === module) {
  main().catch((err) => {
    console.error(err)
    process.exit(1)
  })
}

module.exports = { mfYaw, vanillaYaw, parseArgs }
