# Task 3 — Tic Tac Toe AI 🎮

> **CodSoft Internship | Artificial Intelligence Task 3**

A beautifully designed, browser-based **Tic Tac Toe** game powered by an **unbeatable AI** built with the **Minimax algorithm and Alpha-Beta Pruning**.

---

## 🧠 Algorithm

### Minimax with Alpha-Beta Pruning

The AI uses the **Minimax** algorithm — a recursive decision-making algorithm used in two-player zero-sum games. It explores every possible future game state and picks the move that **maximises the AI's outcome** while **minimising the human's**.

**Alpha-Beta Pruning** significantly optimises Minimax by eliminating branches that cannot possibly affect the final decision:
- **Alpha (α)**: Best score the maximiser (AI) can guarantee so far
- **Beta (β)**: Best score the minimiser (human) can guarantee so far
- A branch is **pruned** when `β ≤ α` — no further exploration needed

```
minimax(board, depth, isMaximising, alpha, beta):
  if terminal state → return heuristic score
  
  if isMaximising:
    for each empty cell:
      score = minimax(board, depth+1, false, alpha, beta)
      alpha = max(alpha, score)
      if beta ≤ alpha → PRUNE (beta cut-off)
    return alpha
  else:
    for each empty cell:
      score = minimax(board, depth+1, true, alpha, beta)
      beta = min(beta, score)
      if beta ≤ alpha → PRUNE (alpha cut-off)
    return beta
```

> **Result:** The AI plays perfectly every time on "Unbeatable" difficulty — it **cannot be beaten**, only drawn at best.

---

## 🎯 Features

| Feature | Detail |
|---|---|
| 🤖 **Unbeatable AI** | Minimax + Alpha-Beta Pruning |
| 🎮 **3 Game Modes** | You go first · AI goes first · 2-Player local |
| 📊 **3 Difficulty Levels** | Easy · Medium · Unbeatable |
| 🏆 **Score Tracking** | Persistent across rounds |
| ✨ **Animations** | SVG win line, pop-in marks, AI thinking indicator |
| ⌨️ **Keyboard Support** | `1-9` keys, `R` reset, `Esc` menu |
| 📱 **Responsive** | Works on all screen sizes |

---

## 🚀 How to Run

No installation required — just open in a browser:

```bash
# Simply open index.html in any modern browser
open index.html
```

Or use a local server:
```bash
npx serve .
# then visit http://localhost:3000
```

---

## 📁 Project Structure

```
Task-3-Tic-Tac-Toe-AI/
├── index.html   ← Game layout & structure
├── style.css    ← Dark glassmorphism design system
├── game.js      ← Minimax AI + game state logic
└── README.md    ← This file
```

---

## 🎨 Tech Stack

- **HTML5** — Semantic structure
- **CSS3** — Glassmorphism, animations, dark theme
- **Vanilla JavaScript** — Zero dependencies, pure logic

---

*Built as part of the CodSoft AI Internship — Task 3*
