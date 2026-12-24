# Fahim Ahamed — Portfolio

Personal portfolio site for **Fahim Ahamed** — data scientist with a background in applied AI research.

**Live**: [f-a-tonmoy.github.io](https://f-a-tonmoy.github.io)

---

## About

Data scientist with a background in applied AI research, turning messy data into models and decisions people can trust across healthcare, NLP, computer vision, and beyond.

- **4+ peer-reviewed AI research papers** (SAGE, Springer, IEEE), 2 more accepted or under review
- **90+ articles** on data science, ML, and responsible AI
- Specialties: explainable AI, computer vision, NLP, adversarial robustness
- Based in NYC · U.S. Permanent Resident · No sponsorship required

**[Resume](assets/fahim-ahamed-resume.pdf)** &nbsp;·&nbsp; **[LinkedIn](https://linkedin.com/in/f-a-tonmoy)** &nbsp;·&nbsp; **[ORCID](https://orcid.org/0009-0006-2638-6521)** &nbsp;·&nbsp; **[Email](mailto:f.a.tonmoy00@gmail.com)**

---

## Pages

| | |
|---|---|
| [Home](https://f-a-tonmoy.github.io) | Overview, current roles, featured work, the three latest data stories, selected writing |
| [Experience](https://f-a-tonmoy.github.io/pages/experience.html) | Timeline of roles + education |
| [Research](https://f-a-tonmoy.github.io/pages/research.html) | Published papers + manuscripts in pipeline |
| [Projects](https://f-a-tonmoy.github.io/pages/projects.html) | Treemap overview, then ML, deep learning, public health analytics, cybersecurity, recommendation systems, software engineering |
| [Data Stories](https://f-a-tonmoy.github.io/pages/data-stories.html) | Long-form analyses of public datasets, published as interactive articles |
| [Writing](https://f-a-tonmoy.github.io/pages/writing.html) | Interactive explainers, plus 90+ technical articles (filterable + searchable) |

---

## Design

The UI is a "Data-Noir" system: a near-black base with a plotting-grid background, one emerald accent, square 3px corners, and two typefaces, **Space Grotesk** for text and **JetBrains Mono** for labels, dates, and metadata.

- **Light and dark themes.** First visit follows the system setting; the toggle overrides it and the choice is remembered.
- **Theme-matched project art.** Every project thumbnail comes in a light and a dark version, and the page swaps between them with the theme.
- **Projects treemap.** An at-a-glance board of all eleven projects, sized by how many each group holds; clicking a tile jumps to the project and draws a trace around its card.
- **Click to enlarge** on project thumbnails and data-story images (native `<dialog>`, keyboard accessible).
- **Contact.** Email links copy the address on desktop and open the mail app on touch devices.
- **No third-party requests on load.** Fonts are self-hosted, and reduced-motion is respected throughout.

---

## Stack

Pure static site — **HTML · CSS · vanilla JavaScript**. No build step. Deployed via GitHub Pages.

```
.
├── index.html         # home (must stay in the root)
├── 404.html           # branded not-found page; also forwards the old page addresses
├── pages/             # experience, research, projects, data-stories, writing (.html)
├── .nojekyll          # tells GitHub Pages to skip Jekyll (pure-HTML site)
├── .github/workflows/ # runs tools/check-articles.js on every push
├── assets/
│   ├── css/styles.css     # single stylesheet
│   ├── js/site.js         # shared chrome injection + interactivity
│   ├── data/articles.js   # article data + the shared article-card renderer
│   ├── webfonts/          # Space Grotesk + JetBrains Mono, Latin subset, woff2
│   ├── project-thumbnails/{light,dark}/   # generated art, one set per theme
│   ├── article-thumbnails/{light,dark}/   # generated art, one set per theme
│   ├── explainers/{light,dark}/           # generated art, one set per theme
│   ├── data-stories/{light,dark}/         # generated art, one set per theme
│   ├── school-logos/
│   └── avatar, favicon, OG image, resume
└── tools/
    └── check-articles.js  # `node tools/check-articles.js`: catches bad article data
```

---

## Local development

```bash
# clone and serve
python -m http.server 8000
# visit http://localhost:8000

# before pushing, after editing assets/data/articles.js (CI runs it on push too)
node tools/check-articles.js
```

## Adding content

- **Article:** add an entry at the top of `assets/data/articles.js` with its light thumbnail path (the dark one is found by swapping the folder). Leave `image` out to show a category placeholder until the art exists. `featured` (1–6, at most one per category, so one of the seven tabs sits out) picks the homepage's six and their order.
- **Data story:** add an `<article class="story">` at the top of `pages/data-stories.html` and renumber the rest. The homepage reads that page and shows its first three, so nothing else needs editing. Add `data-home="off"` to a story to keep it off the homepage.

## Deploy

```bash
git add .
git commit -m "your commit message"
git push
```

GitHub Pages auto-rebuilds on push to `main`. Live in ~30–60s.

---

© 2026 Fahim Ahamed
