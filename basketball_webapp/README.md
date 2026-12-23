# 🏀 Basketball Analysis Web Application

A complete Flask web dashboard for your basketball computer vision pipeline with an **orange and dark gray (#3D3D3D)** theme.

## 📁 Project Structure

```
basketball_webapp/
├── app.py                  # Flask backend
├── templates/
│   └── index.html          # Main UI (single-page application)
├── static/
│   ├── css/
│   │   └── style.css       # Orange & gray theme styling
│   ├── js/
│   │   └── app.js          # Frontend interactivity
│   ├── uploads/            # Uploaded videos/images
│   └── processed/          # Pipeline outputs
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the App

```bash
cd basketball_webapp
python app.py
```

Open **http://localhost:5000** in your browser.

## 🎨 Features

### Screens
1. **Upload** — Drag & drop video/image upload with processing pipeline monitor
2. **Detection & Tracking** — Video player with tracking overlays, ball possession stats, shot detection
3. **Landmarks** — Court keypoint overlay and the share of frames in which the court was found
4. **Dashboard** — Possession, average speed per player, shot log, distance report, final output video

Panels show "—" until an analysis has finished. Nothing on the page is sample data.

### Score Counter
- Real-time score tracking for both teams (Yellow vs Blue)
- Plus/minus controls with animated feedback
- Reset button

### Theme
- **Primary**: `#FF8C00` (Dark Orange)
- **Background**: `#3D3D3D` (Dark Gray)
- Fully responsive with sidebar navigation

## 🔗 How It Runs the Pipeline

The app runs a temporary copy of `main.py` with the uploaded video, the chosen model, and the two jersey colors filled in, then reads the reports it writes. It needs two private weight files, which are not in this repository:

- a detection model in `models/weights/`
- the court keypoint model at `models/weights/court_kp.pt`

If one is missing, the page says which. If the analysis fails, the page shows the error instead of results. Installing `ffmpeg` is recommended so that browsers can play the output videos.

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main dashboard |
| `/upload` | POST | Upload video/image |
| `/process` | POST | Start processing pipeline |
| `/status` | GET | Get processing status & logs |
| `/score` | GET/POST | Get/update score |
| `/results` | GET | Get all processing results |
| `/video/<type>` | GET | Stream processed video |
| `/analytics/<type>` | GET | Get analytics data (JSON/CSV) |
| `/reset` | POST | Reset all state |

## 🛠 Customization

### Change Team Colors
Edit CSS variables in `static/css/style.css`:
```css
:root {
    --team-0: #FF8C00;  /* Yellow team */
    --team-1: #1a3a5c;  /* Blue team */
}
```

### Add More Analytics
Extend the dashboard grid in `templates/index.html` and add corresponding chart logic in `static/js/app.js`.

## 📱 Mobile Support

The app is fully responsive:
- **Desktop**: Full sidebar + wide video panels
- **Tablet**: Collapsed sidebar icons + stacked layouts
- **Mobile**: Hidden sidebar (tap to open) + single column

## 🔒 Notes

- Max upload size: **500MB**
- Supports: MP4, AVI, MOV, MKV, JPG, PNG, WEBP
- Processing runs in a background thread (non-blocking)
- All state is server-side (refresh-safe during processing)

---

Built for your basketball CV pipeline 🏀
