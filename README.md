# PricePilot — PKR Dynamic Pricing Prototype

PricePilot is a front-end academic prototype that estimates a selling price for a small business product. The owner does **not** enter a selling price. They enter product and operating information, and the pricing simulator proposes a price in Pakistani rupees (PKR).

## Business-owner inputs
- Product name and category
- Unit production cost (PKR)
- Monthly labour salary (PKR)
- Available stock and restocking lead time
- Sales history upload (CSV, XLSX or XLS; first worksheet / numeric sales or quantity column)
- Marketing status
- Optional manually observed competitor price (PKR)

## Model estimates
- Seasonal category factor from the current calendar month
- Sales velocity from uploaded history, or a fallback estimate using stock and restocking time
- Inventory coverage / stock risk
- Low, medium or high demand band (shown with red, amber and green styling)
- A model baseline price calculated from unit cost plus allocated labour, with the simulator exploring price levels around that baseline
- Expected units and estimated weekly profit

## Important limitations
This GitHub Pages version runs entirely in the browser. It does **not** currently connect to Google Trends, TikTok, Instagram, Facebook, competitor websites, or live market feeds. Its trend and seasonal signals are illustrative category-based estimates, not verified live social-media trends. Competitor price is optional manual input. Real live market research requires API credentials and a secure backend; do not put API keys in front-end JavaScript.

The Q-learning environment is a simulation, not a model trained on verified real-world market transactions. Use recommendations as decision support, not as guaranteed prices.

## Run / deploy
Open `index.html` locally or deploy the repository with GitHub Pages. XLSX/XLS import uses the SheetJS browser library from jsDelivr; CSV import is handled in-browser.
