// Controller-owned real passive peer; no model, commands, combat or pathfinding.
import mineflayer from 'mineflayer'
const bot = mineflayer.createBot({ host: '127.0.0.1', port: Number(process.env.AIMC_SERVER_PORT ?? 25565), username: 'AIMCPeer', version: '1.20.4', auth: 'offline', respawn: false, logErrors: false })
let closing = false
function close() { if (!closing) { closing = true; bot.quit('Actor scenario controller closed') } }
bot.once('spawn', () => { bot.clearControlStates(); process.stdout.write(JSON.stringify({ ready: true, username: bot.username }) + '\n') })
bot.on('error', error => { process.stderr.write(error.message + '\n'); process.exitCode = 1; close() })
bot.on('kicked', () => { process.exitCode = 1; close() })
process.stdin.resume(); process.stdin.once('end', close)
process.once('SIGTERM', close); process.once('SIGINT', close)
bot.once('end', () => { process.stdin.pause(); process.stdin.destroy() })
