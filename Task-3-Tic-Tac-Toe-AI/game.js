/**
 * TicTacMind — Unbeatable Tic Tac Toe AI
 * Algorithm: Minimax with Alpha-Beta Pruning
 *
 * Board is represented as a flat array of 9:
 *   0 | 1 | 2
 *   ---------
 *   3 | 4 | 5
 *   ---------
 *   6 | 7 | 8
 *
 * Symbols: 'X', 'O', null (empty)
 */

/* ─── Constants ─────────────────────────────────────────── */
const WIN_COMBOS = [
  [0,1,2], [3,4,5], [6,7,8], // rows
  [0,3,6], [1,4,7], [2,5,8], // cols
  [0,4,8], [2,4,6],           // diags
];

// Win-line coordinates for the SVG overlay (in the 300×300 viewBox)
// Each entry: [x1, y1, x2, y2] for the corresponding WIN_COMBOS index
const WIN_LINE_COORDS = [
  [15, 50,  285,  50],   // row 0
  [15, 150, 285, 150],   // row 1
  [15, 250, 285, 250],   // row 2
  [50,  15,  50, 285],   // col 0
  [150,  15, 150, 285],  // col 1
  [250,  15, 250, 285],  // col 2
  [15,   15, 285, 285],  // diag TL-BR
  [285,  15,  15, 285],  // diag TR-BL
];

/* ─── Game State ────────────────────────────────────────── */
let board        = Array(9).fill(null);
let currentTurn  = 'X';      // 'X' or 'O'
let humanSymbol  = 'X';
let aiSymbol     = 'O';
let gameMode     = 'human';  // 'human' | 'ai' | 'two'
let difficulty   = 'hard';   // 'easy' | 'medium' | 'hard'
let gameOver     = false;
let scores       = { X: 0, O: 0, draw: 0 };
let inGame       = false;

/* ─── DOM References ─────────────────────────────────────── */
const cells        = Array.from({length:9}, (_,i) => document.getElementById(`cell-${i}`));
const boardEl      = document.getElementById('board');
const winLine      = document.getElementById('winLine');
const winLineSvg   = document.getElementById('winLineSvg');
const statusText   = document.getElementById('statusText');
const indicatorDot = document.getElementById('indicatorDot');
const scoreXEl     = document.getElementById('scoreX');
const scoreOEl     = document.getElementById('scoreO');
const scoreDrawEl  = document.getElementById('scoreDraw');
const scoreNameX   = document.getElementById('scoreNameX');
const scoreNameO   = document.getElementById('scoreNameO');
const scoreIconX   = document.getElementById('scoreIconX');
const scoreIconO   = document.getElementById('scoreIconO');
const aiThinking   = document.getElementById('aiThinking');
const modePanel    = document.getElementById('modePanel');
const gameArea     = document.getElementById('gameArea');
const modalOverlay = document.getElementById('modalOverlay');
const modalIcon    = document.getElementById('modalIcon');
const modalTitle   = document.getElementById('modalTitle');
const modalSub     = document.getElementById('modalSub');

/* ─── Minimax with Alpha-Beta Pruning ───────────────────── */

/**
 * Returns the winner symbol ('X' or 'O') if there's a winner,
 * 'draw' if the board is full, or null if game continues.
 */
function checkResult(b) {
  for (const [a, c, d] of WIN_COMBOS) {
    if (b[a] && b[a] === b[c] && b[a] === b[d]) return b[a];
  }
  if (b.every(cell => cell !== null)) return 'draw';
  return null;
}

/**
 * Heuristic score for terminal states.
 * The AI always plays as aiSymbol (maximising player).
 * depth is used so the AI prefers faster wins.
 */
function score(result, depth) {
  if (result === aiSymbol)    return 10 - depth;
  if (result === humanSymbol) return depth - 10;
  return 0; // draw
}

/**
 * Minimax with Alpha-Beta Pruning.
 * @param {Array}   b         - current board
 * @param {number}  depth     - current search depth
 * @param {boolean} isMaxing  - true = AI's turn (maximising)
 * @param {number}  alpha     - best already explored option for maximiser
 * @param {number}  beta      - best already explored option for minimiser
 * @returns {number} best score from this position
 */
function minimax(b, depth, isMaxing, alpha, beta) {
  const result = checkResult(b);
  if (result !== null) return score(result, depth);

  if (isMaxing) {
    let best = -Infinity;
    for (let i = 0; i < 9; i++) {
      if (b[i] !== null) continue;
      b[i] = aiSymbol;
      best = Math.max(best, minimax(b, depth + 1, false, alpha, beta));
      b[i] = null;
      alpha = Math.max(alpha, best);
      if (beta <= alpha) break; // ✂ Beta cut-off
    }
    return best;
  } else {
    let best = Infinity;
    for (let i = 0; i < 9; i++) {
      if (b[i] !== null) continue;
      b[i] = humanSymbol;
      best = Math.min(best, minimax(b, depth + 1, true, alpha, beta));
      b[i] = null;
      beta = Math.min(beta, best);
      if (beta <= alpha) break; // ✂ Alpha cut-off
    }
    return best;
  }
}

/**
 * Find the best move for the AI using Minimax + Alpha-Beta.
 * Returns the index of the best cell, or -1 if board is full.
 */
function getBestMove(b) {
  let bestScore = -Infinity;
  let bestMove  = -1;

  for (let i = 0; i < 9; i++) {
    if (b[i] !== null) continue;
    b[i] = aiSymbol;
    const s = minimax(b, 0, false, -Infinity, Infinity);
    b[i] = null;
    if (s > bestScore) {
      bestScore = s;
      bestMove  = i;
    }
  }
  return bestMove;
}

/**
 * Get AI move based on difficulty:
 * - easy:   mostly random
 * - medium: 50% minimax, 50% random
 * - hard:   always perfect minimax
 */
function getAIMove() {
  const empty = board.reduce((acc, v, i) => v === null ? [...acc, i] : acc, []);
  if (empty.length === 0) return -1;

  if (difficulty === 'easy') {
    // Occasionally play smart (20% chance)
    if (Math.random() < 0.2) return getBestMove([...board]);
    return empty[Math.floor(Math.random() * empty.length)];
  }

  if (difficulty === 'medium') {
    // 55% perfect, 45% random
    if (Math.random() < 0.55) return getBestMove([...board]);
    return empty[Math.floor(Math.random() * empty.length)];
  }

  // hard: always perfect
  return getBestMove([...board]);
}

/* ─── UI Helpers ─────────────────────────────────────────── */

function renderMark(cellIndex, symbol) {
  const cell = cells[cellIndex];
  const mark = document.createElement('span');
  mark.className = 'mark';
  mark.textContent = symbol === 'X' ? '✕' : '○';
  cell.appendChild(mark);
  cell.classList.add('taken', symbol === 'X' ? 'cell-x' : 'cell-o');
}

function setStatus(text, colorVar) {
  statusText.textContent = text;
  indicatorDot.style.background = `var(${colorVar})`;
  indicatorDot.style.boxShadow  = `0 0 10px var(${colorVar === '--accent-x' ? '--glow-x' : '--glow-o'})`;
}

function showAIThinking(show) {
  aiThinking.classList.toggle('visible', show);
}

function highlightWinner(comboIndex) {
  const combo = WIN_COMBOS[comboIndex];
  combo.forEach(i => cells[i].classList.add('winner-cell'));

  // Draw SVG win line
  const [x1, y1, x2, y2] = WIN_LINE_COORDS[comboIndex];
  winLineSvg.setAttribute('x1', x1);
  winLineSvg.setAttribute('y1', y1);
  winLineSvg.setAttribute('x2', x2);
  winLineSvg.setAttribute('y2', y2);

  const winner = board[combo[0]];
  winLine.className = `win-line show ${winner === 'X' ? 'x-win' : 'o-win'}`;
}

function showModal(icon, title, sub) {
  modalIcon.textContent  = icon;
  modalTitle.textContent = title;
  modalSub.textContent   = sub;
  modalOverlay.classList.remove('hidden');
}

function updateScoreDisplay() {
  scoreXEl.textContent   = scores.X;
  scoreOEl.textContent   = scores.O;
  scoreDrawEl.textContent = scores.draw;
}

/* ─── Core Game Logic ────────────────────────────────────── */

function makeMove(index, symbol) {
  board[index] = symbol;
  renderMark(index, symbol);
}

function checkAndFinish() {
  // Check winner
  for (let i = 0; i < WIN_COMBOS.length; i++) {
    const [a, b2, c] = WIN_COMBOS[i];
    if (board[a] && board[a] === board[b2] && board[a] === board[c]) {
      const winner = board[a];
      gameOver = true;
      highlightWinner(i);

      scores[winner]++;
      updateScoreDisplay();

      setTimeout(() => {
        const isHumanWinner = (gameMode === 'two')
          ? winner === 'X'
          : winner === humanSymbol;

        if (gameMode === 'two') {
          showModal('🏆', `Player ${winner === 'X' ? '✕' : '○'} Wins!`, 'Great game! Play again?');
        } else if (winner === humanSymbol) {
          showModal('🎉', 'You Win!', difficulty === 'hard'
            ? 'Incredible! You beat an unbeatable AI. Legendary!'
            : 'Well played! Try Unbeatable difficulty next.');
        } else {
          showModal('🤖', 'AI Wins!', difficulty === 'hard'
            ? 'The AI is unbeatable on Hard mode. Can you draw?'
            : 'Try again — you\'ll get it!');
        }
      }, 600);

      return true;
    }
  }

  // Check draw
  if (board.every(cell => cell !== null)) {
    gameOver = true;
    scores.draw++;
    updateScoreDisplay();
    setTimeout(() => showModal('🤝', 'It\'s a Draw!', 'Neither side blinked. Perfectly balanced!'), 400);
    return true;
  }

  return false;
}

/* Human click */
function handleClick(index) {
  if (!inGame || gameOver || board[index] !== null) return;
  if (gameMode !== 'two' && currentTurn !== humanSymbol) return;

  makeMove(index, currentTurn);

  if (checkAndFinish()) return;

  if (gameMode === 'two') {
    currentTurn = currentTurn === 'X' ? 'O' : 'X';
    setStatus(
      `Player ${currentTurn === 'X' ? '✕' : '○'}'s turn`,
      currentTurn === 'X' ? '--accent-x' : '--accent-o'
    );
  } else {
    currentTurn = aiSymbol;
    triggerAIMove();
  }
}

/* AI move */
function triggerAIMove() {
  if (gameOver) return;
  setStatus('AI is thinking…', '--accent-o');
  showAIThinking(true);

  // Small delay for UX feedback
  const delay = difficulty === 'hard' ? 350 : 200;
  setTimeout(() => {
    showAIThinking(false);
    if (gameOver) return;

    const move = getAIMove();
    if (move === -1) return;

    makeMove(move, aiSymbol);

    if (!checkAndFinish()) {
      currentTurn = humanSymbol;
      setStatus('Your turn', '--accent-x');
    }
  }, delay);
}

/* ─── Game Setup / Reset ─────────────────────────────────── */

function resetBoard() {
  board    = Array(9).fill(null);
  gameOver = false;

  cells.forEach(cell => {
    cell.className = 'cell';
    cell.innerHTML = '';
  });

  winLine.className = 'win-line';
  winLineSvg.setAttribute('x1', 0);
  winLineSvg.setAttribute('y1', 0);
  winLineSvg.setAttribute('x2', 0);
  winLineSvg.setAttribute('y2', 0);

  modalOverlay.classList.add('hidden');
  showAIThinking(false);
}

function startGame(mode) {
  gameMode = mode;
  inGame   = true;
  scores   = { X: 0, O: 0, draw: 0 };

  // Assign symbols
  if (mode === 'human') {
    humanSymbol = 'X'; aiSymbol = 'O';
    currentTurn = 'X';
  } else if (mode === 'ai') {
    humanSymbol = 'O'; aiSymbol = 'X';
    currentTurn = 'X';
  } else {
    // two-player
    currentTurn = 'X';
  }

  // Update score labels
  if (mode === 'two') {
    scoreNameX.textContent = 'Player ✕';
    scoreNameO.textContent = 'Player ○';
    scoreIconX.textContent = '✕';
    scoreIconO.textContent = '○';
  } else {
    const youLabel = humanSymbol === 'X' ? 'You (✕)' : 'You (○)';
    const aiLabel  = humanSymbol === 'X' ? 'AI (○)' : 'AI (✕)';

    if (humanSymbol === 'X') {
      scoreNameX.textContent = 'You';
      scoreNameO.textContent = 'AI';
      scoreIconX.textContent = '✕';
      scoreIconO.textContent = '○';
    } else {
      scoreNameX.textContent = 'AI';
      scoreNameO.textContent = 'You';
      scoreIconX.textContent = '✕';
      scoreIconO.textContent = '○';
    }
  }

  updateScoreDisplay();
  resetBoard();

  // Show game area
  modePanel.classList.add('hidden');
  gameArea.classList.remove('hidden');

  // If AI goes first
  if (mode === 'ai') {
    setStatus('AI is thinking…', '--accent-o');
    triggerAIMove();
  } else {
    setStatus(
      mode === 'two' ? 'Player ✕\'s turn' : 'Your turn',
      '--accent-x'
    );
  }
}

function resetGame() {
  modalOverlay.classList.add('hidden');
  resetBoard();

  // Determine who goes first this round
  if (gameMode === 'ai') {
    currentTurn = 'X'; // AI is X, goes first
    setStatus('AI is thinking…', '--accent-o');
    triggerAIMove();
  } else {
    currentTurn = 'X';
    setStatus(
      gameMode === 'two' ? 'Player ✕\'s turn' : 'Your turn',
      '--accent-x'
    );
  }
}

function backToMenu() {
  inGame   = false;
  gameOver = false;
  modalOverlay.classList.add('hidden');
  gameArea.classList.add('hidden');
  modePanel.classList.remove('hidden');
  resetBoard();
}

/* ─── Difficulty ─────────────────────────────────────────── */
function setDifficulty(level) {
  difficulty = level;
  document.querySelectorAll('.diff-btn').forEach(btn => btn.classList.remove('active'));
  document.getElementById(`diff${level.charAt(0).toUpperCase() + level.slice(1)}`).classList.add('active');
}

/* ─── Keyboard support ───────────────────────────────────── */
document.addEventListener('keydown', (e) => {
  if (!inGame || gameOver) return;
  if (e.key >= '1' && e.key <= '9') {
    const idx = parseInt(e.key) - 1;
    handleClick(idx);
  }
  if (e.key === 'r' || e.key === 'R') resetGame();
  if (e.key === 'Escape') backToMenu();
});
