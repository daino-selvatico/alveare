// Service worker minimo: serve solo perché il browser proponga l'installazione. Nessuna cache, così
// la UI e le risposte delle API sono sempre quelle del server.
self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()))
self.addEventListener('fetch', () => {})
