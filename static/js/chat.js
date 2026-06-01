// ================================================================
//  chat.js — ShopBot Pro (Python/Flask version)
//  Communicates with Flask backend via SSE streaming + REST API
// ================================================================

const FAQS = [
  'Where is my order?', 'How do I return an item?', 'What payment methods do you accept?',
  'I received a damaged item', 'How long does shipping take?', 'Can I cancel my order?',
  'Do you have any discount codes?', 'How do I track my shipment?',
  'What is your refund policy?', 'How do I change my delivery address?',
  'My order is late, what should I do?', 'Can I exchange an item?',
  'Do you offer free shipping?', 'How do I contact a human agent?'
];

const Chat = {
  busy: false,
  history: [],   // {role, content} sent to backend

  init() {
    this.bindEvents();
    this.applyTheme();
    this.addMessage('bot', "Hi! 👋 I'm ShopBot, your ShopNow support assistant. I can help with orders, returns, shipping, and more. What can I do for you today?");
  },

  bindEvents() {
    document.getElementById('send-btn').addEventListener('click', () => this.handleSend());
    document.getElementById('user-input').addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.handleSend(); }
    });
    document.getElementById('user-input').addEventListener('input', e => {
      e.target.style.height = 'auto';
      e.target.style.height = Math.min(e.target.scrollHeight, 120) + 'px';
      this.updateFaqSuggestions(e.target.value);
    });
    document.getElementById('clear-btn').addEventListener('click', () => this.clearChat());
    document.getElementById('theme-toggle').addEventListener('click', () => this.toggleTheme());
    document.getElementById('ticket-btn').addEventListener('click', () => this.openTicketModal());
    document.getElementById('ticket-close').addEventListener('click', () => this.closeTicketModal());
    document.getElementById('ticket-submit').addEventListener('click', () => this.submitTicket());
    document.getElementById('order-search').addEventListener('input', e => this.filterOrders(e.target.value));
    document.querySelectorAll('.nav-chip').forEach(btn => {
      btn.addEventListener('click', () => this.sendMessage(btn.getAttribute('data-msg')));
    });
  },

  handleSend() {
    if (this.busy) return;
    const inp = document.getElementById('user-input');
    const text = inp.value.trim();
    if (!text) return;
    inp.value = ''; inp.style.height = 'auto';
    this.hideFaqSuggestions();
    this.sendMessage(text);
  },

  async sendMessage(text) {
    if (this.busy) return;
    this.busy = true;
    this.setSendDisabled(true);
    this.addMessage('user', text);
    this.detectLang(text);

    const botMsgEl = this.addStreamingMessage();

    try {
      await this.streamFromServer(text, botMsgEl);
    } catch (err) {
      botMsgEl.querySelector('.bubble').textContent = '⚠️ Error: ' + err.message;
    }

    this.busy = false;
    this.setSendDisabled(false);
    document.getElementById('user-input').focus();
  },

  async streamFromServer(text, botMsgEl) {
    const resp = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history: this.history })
    });

    if (!resp.ok) throw new Error('Server error ' + resp.status);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let fullText = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split('\n');
      buffer = lines.pop(); // Keep incomplete line

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.type === 'meta') {
            this.showIntentBar(data.intent, data.sentiment);
          } else if (data.type === 'token') {
            fullText += data.token;
            this.updateStreamingMessage(botMsgEl, fullText);
          } else if (data.type === 'done') {
            fullText = data.full;
            this.finalizeStreamingMessage(botMsgEl, fullText);
            // Update history for next turn
            this.history.push({ role: 'user', content: text });
            this.history.push({ role: 'assistant', content: fullText });
            if (this.history.length > 20) this.history = this.history.slice(-20);
          } else if (data.type === 'error') {
            throw new Error(data.message);
          }
        } catch (e) {
          if (e.message !== 'error') console.warn('Parse err:', e);
        }
      }
    }
  },

  showIntentBar(intent, sentiment) {
    const bar = document.getElementById('intent-bar');
    const intentEl = document.getElementById('intent-label');
    const sentimentEl = document.getElementById('sentiment-label');
    intentEl.innerHTML = `<span class="intent-tag">🎯 ${intent.replace(/_/g,' ')}</span>`;
    const sentEmoji = { positive: '😊', neutral: '😐', negative: '😟' }[sentiment] || '😐';
    sentimentEl.innerHTML = `<span class="sentiment-tag ${sentiment}">${sentEmoji} ${sentiment}</span>`;
    bar.style.display = 'flex';
  },

  // ── Message Rendering ──
  addMessage(role, text) {
    const msgs = document.getElementById('messages');
    const wrap = document.createElement('div');
    wrap.className = `message ${role}`;
    wrap.innerHTML = `
      <div class="avatar">${role === 'user' ? '👤' : '🛍️'}</div>
      <div class="bubble-wrap">
        <div class="bubble">${this.escapeHTML(text)}</div>
        <span class="msg-time">${this.timeNow()}</span>
      </div>`;
    msgs.appendChild(wrap);
    this.scrollBottom();
    return wrap;
  },

  addStreamingMessage() {
    const msgs = document.getElementById('messages');
    const wrap = document.createElement('div');
    wrap.className = 'message bot';
    wrap.innerHTML = `
      <div class="avatar">🛍️</div>
      <div class="bubble-wrap">
        <div class="bubble streaming-bubble"><span class="cursor">▋</span></div>
        <span class="msg-time">${this.timeNow()}</span>
      </div>`;
    msgs.appendChild(wrap);
    this.scrollBottom();
    return wrap;
  },

  updateStreamingMessage(el, text) {
    el.querySelector('.bubble').innerHTML = this.escapeHTML(text) + '<span class="cursor">▋</span>';
    this.scrollBottom();
  },

  finalizeStreamingMessage(el, text) {
    const bubble = el.querySelector('.bubble');
    bubble.innerHTML = this.escapeHTML(text);
    bubble.classList.remove('streaming-bubble');
    this.addFeedbackButtons(el);
    this.scrollBottom();
  },

  addFeedbackButtons(el) {
    const wrap = el.querySelector('.bubble-wrap');
    const fb = document.createElement('div');
    fb.className = 'feedback-row';
    fb.innerHTML = `<span>Helpful?</span>
      <button class="fb-btn" onclick="Chat.feedback(this, 1)">👍</button>
      <button class="fb-btn" onclick="Chat.feedback(this, 0)">👎</button>`;
    wrap.appendChild(fb);
  },

  async feedback(btn, val) {
    const row = btn.parentElement;
    row.innerHTML = val ? '<span class="fb-thanks">Thanks! 😊</span>' : '<span class="fb-thanks">Sorry about that 😔</span>';
    await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ value: val })
    });
  },

  // ── FAQ Suggestions ──
  updateFaqSuggestions(query) {
    const box = document.getElementById('faq-suggestions');
    if (!query || query.length < 2) { box.style.display = 'none'; return; }
    const q = query.toLowerCase();
    const matches = FAQS.filter(f => f.toLowerCase().includes(q)).slice(0, 4);
    if (!matches.length) { box.style.display = 'none'; return; }
    box.innerHTML = matches.map(m =>
      `<div class="faq-item" onclick="Chat.pickFaq('${m.replace(/'/g, "\\'")}')">${m}</div>`
    ).join('');
    box.style.display = 'block';
  },

  pickFaq(text) {
    document.getElementById('user-input').value = text;
    this.hideFaqSuggestions();
    this.handleSend();
  },

  hideFaqSuggestions() {
    document.getElementById('faq-suggestions').style.display = 'none';
  },

  // ── Order Search (client-side filter) ──
  filterOrders(val) {
    const cards = document.querySelectorAll('.order-card');
    const q = val.toLowerCase();
    cards.forEach(card => {
      const name = card.querySelector('.order-name').textContent.toLowerCase();
      const id   = card.querySelector('.order-id').textContent.toLowerCase();
      card.style.display = (!q || name.includes(q) || id.includes(q)) ? '' : 'none';
    });
  },

  askAboutOrder(id) {
    this.sendMessage(`What is the status of my order #${id}?`);
  },

  // ── Ticket Modal ──
  openTicketModal()  { document.getElementById('ticket-modal').style.display = 'flex'; },
  closeTicketModal() { document.getElementById('ticket-modal').style.display = 'none'; },

  async submitTicket() {
    const issue = document.getElementById('ticket-issue').value.trim();
    const email = document.getElementById('ticket-email').value.trim();
    if (!issue || !email) { alert('Please fill in all fields.'); return; }

    const res = await fetch('/api/ticket', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, issue })
    });
    const data = await res.json();

    this.closeTicketModal();
    document.getElementById('ticket-issue').value = '';
    document.getElementById('ticket-email').value = '';
    this.addMessage('bot',
      `✅ Your support ticket has been created! Ticket ID: ${data.id}. ` +
      `Our team will reach out to ${email} within 24 hours. ` +
      `You can track your ticket status in the Tickets page.`
    );
  },

  // ── CSAT ──
  showCSAT() {
    if (document.getElementById('csat-banner')) return;
    const banner = document.createElement('div');
    banner.id = 'csat-banner';
    banner.className = 'csat-banner';
    banner.innerHTML = `
      <p>How was your experience today?</p>
      <div class="csat-stars">
        ${[1,2,3,4,5].map(i => `<button class="star-btn" onclick="Chat.submitCSAT(${i})">⭐</button>`).join('')}
      </div>
      <button class="csat-skip" onclick="this.parentElement.remove()">Skip</button>`;
    document.getElementById('messages').appendChild(banner);
    this.scrollBottom();
  },

  async submitCSAT(score) {
    await fetch('/api/csat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ score })
    });
    const banner = document.getElementById('csat-banner');
    if (banner) banner.innerHTML = `<p>Thanks for rating us ${score}/5 ⭐ We appreciate your feedback!</p>`;
  },

  // ── Clear ──
  clearChat() {
    if (this.history.length > 2) this.showCSAT();
    setTimeout(() => {
      this.history = [];
      document.getElementById('messages').innerHTML = '';
      document.getElementById('intent-bar').style.display = 'none';
      this.addMessage('bot', "Hi! 👋 I'm ShopBot, your ShopNow support assistant. How can I help you today?");
    }, this.history.length > 2 ? 3000 : 0);
  },

  // ── Language Detection ──
  detectLang(text) {
    const hindiChars = /[\u0900-\u097F]/;
    const teluguChars = /[\u0C00-\u0C7F]/;
    const badge = document.getElementById('lang-badge');
    if (hindiChars.test(text))  { badge.textContent = '🌐 HI'; return; }
    if (teluguChars.test(text)) { badge.textContent = '🌐 TE'; return; }
    badge.textContent = '🌐 EN';
  },

  // ── Theme ──
  toggleTheme() {
    const isDark = document.body.classList.toggle('dark');
    localStorage.setItem('sb_theme', isDark ? 'dark' : 'light');
    document.getElementById('theme-toggle').textContent = isDark ? '☀️' : '🌙';
  },
  applyTheme() {
    if (localStorage.getItem('sb_theme') === 'dark') {
      document.body.classList.add('dark');
      document.getElementById('theme-toggle').textContent = '☀️';
    }
  },

  // ── Utils ──
  setSendDisabled(v) { document.getElementById('send-btn').disabled = v; },
  scrollBottom() {
    const m = document.getElementById('messages');
    m.scrollTop = m.scrollHeight;
  },
  timeNow() {
    return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  },
  escapeHTML(str) {
    return String(str)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/\n/g, '<br>');
  }
};

document.addEventListener('DOMContentLoaded', () => Chat.init());
