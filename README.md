# UruhaRemake

## UruhaBrain 介紹影片

[![播放 UruhaBrain 介紹影片](docs/uruha-demo-preview.jpg)](https://htmlpreview.github.io/?https://raw.githubusercontent.com/e1t025b3001/copyhuman02/9ac1b8dedf90d2c50ad3b4b45b45f8be2272076e/index.html)

[▶ 觀看 UruhaBrain 介紹影片（3 分 51 秒）](https://htmlpreview.github.io/?https://raw.githubusercontent.com/e1t025b3001/copyhuman02/9ac1b8dedf90d2c50ad3b4b45b45f8be2272076e/index.html) · [下載原始 MP4](https://raw.githubusercontent.com/e1t025b3001/copyhuman02/9ac1b8dedf90d2c50ad3b4b45b45f8be2272076e/uruha-demo-v2.2.mp4)


本專案包含一個簡單的 Python 腳本與原始推文檔案。以下說明如何把此資料夾變成可以推到 GitHub 的儲存庫。

步驟：

1. 初始化（如果尚未）：

```
git init
```

2. 新增檔案並提交：

```
git add .
git commit -m "Initial commit"
```

3. 在 GitHub 建立遠端儲存庫：
- 可使用 GitHub 網站手動建立，或使用 `gh` CLI：

```
gh repo create <owner>/<repo> --public --source=. --remote=origin --push
```

4. 或者手動新增遠端並推送：

```
git remote add origin https://github.com/<user>/<repo>.git
git branch -M main
git push -u origin main
```

如果你希望我幫你在本地執行 `git add` 與 `git commit`，或協助用 `gh` 建立並推送，請告訴我。