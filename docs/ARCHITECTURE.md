# Lingvex System Architecture

User -> Browser -> Render Static Website
                     |
                     v
                Flask API on Render
                     |
                     v
                Google Gemini API
                     |
                     v
                Translation Response
                     |
                     v
                Browser Display

The frontend handles input, results, speech, copy,
swap and locally stored translation history.

The backend handles request validation, language
detection, translation and target-script checks.

Browser speech provides fast playback where supported.
