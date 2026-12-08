# NTU-PP-MiniConf 2026 Rebuttal 範本（一頁 PDF）

格式和投稿論文相同：`acmart` + `sigplan` + `10pt`，雙欄、匿名。

## 使用方式
- **Overleaf**：New Project → Upload Project → 選這個 zip，主檔是 `rebuttal.tex`。
- **本機**：`latexmk -pdf rebuttal.tex`

把 `\papernum`、`\papertitle` 改成你們的論文編號和標題，然後每位 reviewer 寫一節（`\section*{Reviewer poT9}`），reviewer 代號照 OpenReview 上顯示的寫。

## 規定（違反者，reviewer 與 AC 可不予採計）
1. **總共只能一頁**：含圖、表、參考文獻。超過一頁的部分不看。
2. **不可更改格式**：不能用 `\vspace`、縮小字級（`\small`、`\footnotesize` 等）、改邊界、行距或欄距。圖說至少 9pt，圖表內文字至少 8pt。
3. **保持匿名**：不能出現姓名、單位，或可辨識身分的連結。
4. **不可附外部連結**：不能連到程式碼、影片或額外結果。
5. 可以補充新的實驗結果、圖或表來回應 reviewer，但不要加入跟審稿意見無關的新貢獻。
6. 上傳到 OpenReview 的 Author Rebuttal，每篇論文一份，整組共用。截止時間 12/10（四）23:59。
