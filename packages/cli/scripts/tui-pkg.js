const fs = require('fs')
fs.mkdirSync('dist/tui', { recursive: true })
fs.writeFileSync('dist/tui/package.json', JSON.stringify({ type: 'module' }) + '\n')
