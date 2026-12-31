const $ = (id) => document.getElementById(id);
const files = "abcdefgh";
const names = {p:"pawn", n:"knight", b:"bishop", r:"rook", q:"queen", k:"king"};
const base = '<path d="M15 53 Q16 49 21 47 L43 47 Q48 49 49 53 L50 56 H14 Z"/><path class="detail" d="M19 52 H45"/>';
const shapes = {
  p: '<circle cx="32" cy="19" r="8"/><path d="M24 27 Q26 32 23 38 L19 47 H45 L41 38 Q38 32 40 27 Z"/><path class="detail" d="M25 29 H39"/>',
  r: '<path d="M19 12 H25 V18 H29 V12 H35 V18 H39 V12 H45 V24 L41 28 L40 43 L44 47 H20 L24 43 L23 28 L19 24 Z"/><path class="detail" d="M23 25 H41 M24 40 H40"/>',
  n: '<path d="M20 47 Q19 40 26 34 L22 29 L16 31 L13 26 L22 17 L26 11 L30 16 Q43 15 46 27 Q49 38 42 47 Z"/><path class="detail" d="M30 21 Q40 23 40 34 M18 26 L23 24"/><circle class="detail" cx="27" cy="22" r="1.5"/>',
  b: '<path d="M32 9 Q43 19 42 26 Q41 32 36 35 L41 43 L44 47 H20 L23 43 L28 35 Q22 32 22 26 Q21 19 32 9 Z"/><path class="detail" d="M35 16 L28 26 M25 35 H39"/>',
  q: '<path d="M18 21 L24 32 L27 19 L32 32 L37 19 L40 32 L46 21 L41 40 L44 47 H20 L23 40 Z"/><circle cx="17" cy="18" r="3"/><circle cx="27" cy="16" r="3"/><circle cx="37" cy="16" r="3"/><circle cx="47" cy="18" r="3"/><path class="detail" d="M23 39 H41"/>',
  k: '<path d="M29 9 H35 V14 H40 V19 H35 V24 H29 V19 H24 V14 H29 Z"/><path d="M25 25 Q18 24 20 32 L25 39 L22 47 H42 L39 39 L44 32 Q46 24 39 25 Q35 25 32 30 Q29 25 25 25 Z"/><path class="detail" d="M25 39 H39"/>'
};
function pieceSvg(symbol) {
  const color = symbol === symbol.toUpperCase() ? "white" : "black";
  return `<svg class="piece ${color}" viewBox="0 0 64 64" aria-hidden="true" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round">${shapes[symbol.toLowerCase()]}${base}</svg>`;
}

let game = null;
let human = "white";
let selected = null;
let busy = false;
let promotionChoices = [];

async function request(path, payload) {
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Unable to reach the bot.");
  return data;
}
function setBusy(value) {
  busy = value;
  $("busy").hidden = !value;
  for (const id of ["side", "new-game", "undo"]) $(id).disabled = value;
}
function error(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}
function squares() {
  const fs = [...files], rs = [8,7,6,5,4,3,2,1];
  if (human === "black") { fs.reverse(); rs.reverse(); }
  return rs.flatMap((rank) => fs.map((file) => file + rank));
}
function renderBoard() {
  const board = $("board");
  board.replaceChildren();
  if (!game) return;
  const last = game.moves.at(-1) || "";
  const targets = new Set(game.legal.filter((m) => m.slice(0,2) === selected).map((m) => m.slice(2,4)));
  const order = squares();
  order.forEach((square, i) => {
    const symbol = game.pieces[square];
    const dark = (files.indexOf(square[0]) + Number(square[1]) - 1) % 2 === 0;
    const el = document.createElement("button");
    el.type = "button";
    el.className = "square " + (dark ? "dark" : "light");
    if (selected === square) el.classList.add("selected");
    if (last.slice(0,2) === square || last.slice(2,4) === square) el.classList.add("last");
    if (targets.has(square) && symbol) el.classList.add("capture");
    el.dataset.square = square;
    el.setAttribute("aria-label", square + (symbol ? ` ${symbol === symbol.toUpperCase() ? "white" : "black"} ${names[symbol.toLowerCase()]}` : " empty"));
    el.setAttribute("aria-pressed", String(selected === square));
    if (symbol) el.innerHTML = pieceSvg(symbol);
    if (targets.has(square) && !symbol) {
      const dot = document.createElement("span"); dot.className = "dot"; el.append(dot);
    }
    if (i % 8 === 0) {
      const rank = document.createElement("span"); rank.className = "coord rank";
      rank.textContent = square[1]; el.append(rank);
    }
    if (i >= 56) {
      const file = document.createElement("span"); file.className = "coord file";
      file.textContent = square[0]; el.append(file);
    }
    el.addEventListener("click", () => onSquare(square));
    board.append(el);
  });
}
function render() {
  renderBoard();
  if (!game) return;
  $("turn-badge").textContent = game.result || (game.turn === "white" ? "White to move" : "Black to move");
  $("hint").textContent = game.result || (busy ? "Bot is thinking…" : selected ? "Choose a highlighted square." : "Select a piece to see its legal moves.");
  $("move-count").textContent = `${game.history.length} moves`;
  const body = $("history"); body.replaceChildren();
  game.history.forEach((entry) => {
    const tr = document.createElement("tr");
    for (const value of [entry.number, entry.white, entry.black || "–"]) {
      const td = document.createElement("td"); td.textContent = value; tr.append(td);
    }
    body.append(tr);
  });
  $("empty-history").hidden = game.history.length > 0;
  $("undo").disabled = busy || game.moves.length < (human === "black" ? 2 : 1);
  document.querySelector(".history-scroll").scrollTop = document.querySelector(".history-scroll").scrollHeight;
}
async function turn(move) {
  if (busy) return;
  error(""); setBusy(true); selected = null; render();
  try {
    game = await request("/api/turn", {moves:game ? game.moves : [], human, ...(move ? {move} : {})});
    if (game.bot_info && game.bot_info.move) await boardMessage(`Move played: ${game.bot_info.move}`);
    else if (move) await boardMessage(`Move played: ${move}`);
  } catch (e) { error(e.message); }
  finally { setBusy(false); render(); }
}
async function boardMessage(message) { const bubble = $("board-message"); try { bubble.textContent = await localQwen(message); } catch (e) { try { const data = await request("/api/chat", {message, moves:game ? game.moves : []}); bubble.textContent = data.reply; } catch (_) { bubble.textContent = message; } } }
async function localQwen(message) {
  const response = await fetch("http://127.0.0.1:8080/v1/chat/completions", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({messages:[{role:"system",content:"You are a witty, respectful chess commentator. Reply in one or two short sentences."},{role:"user",content:message}],max_tokens:100,temperature:0.8})});
  if (!response.ok) throw new Error("Local Qwen is unavailable");
  const data = await response.json(); return data.choices[0].message.content.trim();
}
function onSquare(square) {
  if (busy || !game || game.result || game.turn !== human) return;
  const choices = game.legal.filter((m) => m.slice(0,2) === selected && m.slice(2,4) === square);
  if (choices.length === 1) { turn(choices[0]); return; }
  if (choices.length > 1) {
    promotionChoices = choices;
    const options = $("promotion-options"); options.replaceChildren();
    choices.forEach((move) => {
      const button = document.createElement("button");
      button.textContent = names[move[4]].replace(/^./, (c) => c.toUpperCase());
      button.addEventListener("click", () => { $("promotion").close(); turn(move); });
      options.append(button);
    });
    $("promotion").showModal(); return;
  }
  const piece = game.pieces[square];
  const own = piece && (piece === piece.toUpperCase() ? "white" : "black") === human;
  selected = own && game.legal.some((m) => m.slice(0,2) === square) && selected !== square ? square : null;
  render();
  $("board").querySelector(`[data-square="${square}"]`)?.focus({preventScroll:true});
}
async function newGame() {
  if (busy) return;
  $("chat-log").innerHTML = '<p class="empty">Ask the board anything.</p>';
  $("board-message").textContent = "Make your move. I am watching the board.";
  human = $("side").value; selected = null; game = null; error("");
  setBusy(true);
  try {
    game = await request("/api/state", {moves:[], human});
  } catch (e) { error(e.message); }
  finally { setBusy(false); render(); }
  if (game && human === "black") await turn();
}
async function undo() {
  if (busy || !game) return;
  const moves = [...game.moves];
  if (moves.length < (human === "black" ? 2 : 1)) return;
  moves.pop();
  while (moves.length && (moves.length % 2 === 0 ? "white" : "black") !== human) moves.pop();
  setBusy(true); error(""); selected = null;
  try { game = await request("/api/state", {moves, human}); }
  catch (e) { error(e.message); }
  finally { setBusy(false); render(); }
}
$("new-game").addEventListener("click", newGame);
$("side").addEventListener("change", newGame);
$("undo").addEventListener("click", undo);
async function chat(event) { event.preventDefault(); const input = $("chat-input"), message = input.value.trim(); if (!message || !game) return; input.value = ""; const log = $("chat-log"); if (log.querySelector(".empty")) log.replaceChildren(); const you = document.createElement("p"); you.className = "chat-you"; you.textContent = "You: " + message; log.append(you); try { let reply; try { reply = await localQwen(message + "\nCurrent moves: " + game.moves.join(" ")); } catch (_) { reply = (await request("/api/chat", {message, moves:game.moves})).reply; } const bot = document.createElement("p"); bot.className = "chat-bot"; bot.textContent = "Board: " + reply; log.append(bot); $("board-message").textContent = reply; } catch (e) { error(e.message); } log.scrollTop = log.scrollHeight; }
$("chat-form").addEventListener("submit", chat);
$("cancel-promotion").addEventListener("click", () => $("promotion").close());
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && selected) { selected = null; render(); }
});
newGame();
