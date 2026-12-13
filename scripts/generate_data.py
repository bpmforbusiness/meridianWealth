"""Generate reproducible synthetic SQLite data and sample PDFs for Meridian Wealth."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "meridian.db"
PDFS_DIR = ROOT_DIR / "data" / "pdfs"

SEED = 42


# ---------------------------------------------------------------------------
# 1. SQLite generation
# ---------------------------------------------------------------------------

def generate_sqlite_db(db_path: Path = DB_PATH, seed: int = SEED) -> dict[str, int]:
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE advisors (
            advisor_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT NOT NULL
        );

        CREATE TABLE clients (
            client_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            advisor_id TEXT NOT NULL,
            risk_profile TEXT NOT NULL CHECK (risk_profile IN ('Conservative', 'Moderate', 'Aggressive')),
            region TEXT NOT NULL,
            onboarded_date TEXT NOT NULL,
            FOREIGN KEY (advisor_id) REFERENCES advisors(advisor_id)
        );

        CREATE TABLE accounts (
            account_id TEXT PRIMARY KEY,
            client_id TEXT NOT NULL,
            account_type TEXT NOT NULL CHECK (account_type IN ('Brokerage', 'IRA', 'Roth IRA', 'Trust')),
            opened_date TEXT NOT NULL,
            FOREIGN KEY (client_id) REFERENCES clients(client_id)
        );

        CREATE TABLE holdings (
            holding_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            ticker TEXT NOT NULL,
            asset_class TEXT NOT NULL CHECK (asset_class IN ('Equity', 'Fixed Income', 'Alternatives', 'Cash')),
            quantity REAL NOT NULL,
            market_value REAL NOT NULL,
            as_of_date TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );

        CREATE TABLE transactions (
            txn_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            txn_date TEXT NOT NULL,
            txn_type TEXT NOT NULL CHECK (txn_type IN ('Buy', 'Sell', 'Dividend', 'Deposit', 'Withdrawal', 'Fee')),
            ticker TEXT,
            amount REAL NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        """
    )

    advisors = [
        ("ADV001", "Sarah Chen", "Northeast"),
        ("ADV002", "Marcus Vance", "West"),
        ("ADV003", "Elena Rostova", "Midwest"),
        ("ADV004", "David Okafor", "South"),
        ("ADV005", "Claire Bennett", "Mid-Atlantic"),
    ]
    cur.executemany("INSERT INTO advisors VALUES (?, ?, ?)", advisors)

    first_names = [
        "James", "Olivia", "Liam", "Sophia", "Noah", "Ava", "Ethan", "Mia",
        "Lucas", "Isabella", "Mason", "Charlotte", "Logan", "Amelia", "Jacob",
        "Harper", "Michael", "Evelyn", "Benjamin", "Abigail", "Daniel", "Emily",
        "Henry", "Elizabeth", "Sebastian", "Sofia", "Jack", "Avery", "Owen", "Ella",
        "Samuel", "Scarlett", "Matthew", "Grace", "Joseph", "Chloe", "Levi", "Victoria",
        "Mateo", "Riley", "Wyatt", "Aria", "Julian", "Lily", "Grayson", "Nora",
        "Leo", "Zoey", "Nathan", "Hannah",
    ]
    last_names = [
        "Whitaker", "Sterling", "Kensington", "Mercer", "Halloway", "Prescott",
        "Caldwell", "Sinclair", "Vandenberg", "Bramwell", "Ashford", "Montague",
        "Aldridge", "Beaumont", "Carrington", "Davenport", "Ellington", "Fairfax",
        "Gallagher", "Hawthorne", "Kincaid", "Lancaster", "MacAllister", "Northrop",
        "Pemberton",
    ]
    risk_profiles = ["Conservative", "Moderate", "Aggressive"]
    regions = ["Northeast", "West", "Midwest", "South", "Mid-Atlantic"]

    clients: list[tuple[str, str, str, str, str, str]] = []
    # Guarantee deterministic, balanced distribution across advisors & risk profiles
    for i in range(50):
        cid = f"CL{i + 1:03d}"
        name = f"{first_names[i]} {last_names[i % len(last_names)]}"
        adv_id, _, adv_region = advisors[i % len(advisors)]
        # Make first 15 balanced, rest weighted
        if i < 15:
            rp = risk_profiles[i % 3]
        else:
            rp = rng.choices(risk_profiles, weights=[0.30, 0.42, 0.28], k=1)[0]
        region = adv_region if rng.random() < 0.8 else rng.choice(regions)
        onboarded = date(2019, 1, 1) + timedelta(days=rng.randint(0, 2100))
        clients.append((cid, name, adv_id, rp, region, onboarded.isoformat()))

    cur.executemany("INSERT INTO clients VALUES (?, ?, ?, ?, ?, ?)", clients)

    account_types = ["Brokerage", "IRA", "Roth IRA", "Trust"]
    accounts: list[tuple[str, str, str, str]] = []
    acc_idx = 1
    for cid, _, _, _, _, onboarded_str in clients:
        onboarded_dt = date.fromisoformat(onboarded_str)
        n_accts = 2  # 50 * 2 = 100 accounts
        chosen_types = rng.sample(account_types, k=n_accts)
        for acct_type in chosen_types:
            aid = f"ACC-{acc_idx:06d}"
            acc_idx += 1
            opened = onboarded_dt + timedelta(days=rng.randint(0, 120))
            if opened > date(2026, 6, 1):
                opened = date(2026, 6, 1)
            accounts.append((aid, cid, acct_type, opened.isoformat()))

    cur.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?)", accounts)

    tickers_by_class = {
        "Equity": [("MGFDX", 145.0), ("VTI", 285.0), ("QQQ", 510.0), ("AAPL", 230.0), ("MSFT", 430.0)],
        "Fixed Income": [("MCBFX", 102.0), ("AGG", 99.0), ("TLT", 92.0), ("BND", 73.0)],
        "Alternatives": [("MRAFX", 64.0), ("GLD", 242.0), ("VNQ", 89.0)],
        "Cash": [("MMFXX", 1.0), ("VMFXX", 1.0)],
    }

    # Build client -> accounts mapping
    client_accounts: dict[str, list[str]] = {}
    for aid, cid, _, _ in accounts:
        client_accounts.setdefault(cid, []).append(aid)

    # Design intentional concentration breaches for specific Conservative and Aggressive/Moderate clients
    # so demo questions #3 ("Which of my clients have over 60% in equities?")
    # and #4 ("Are any Conservative clients in breach of the concentration policy?") work richly.
    conservative_clients = [c for c in clients if c[3] == "Conservative"]
    breaching_conservatives = {c[0] for c in conservative_clients[:3]}  # includes CL001 (ADV001) & CL004 (ADV004)
    # Also ensure ADV001 and ADV002 have clients with >60% Equity
    high_equity_clients = {"CL001", "CL002", "CL006", "CL007", "CL012"}

    as_of_dates = ["2026-09-30", "2026-12-01"]
    holdings: list[tuple[str, str, str, str, float, float, str]] = []
    h_idx = 1

    for cid, _, adv_id, rp, _, _ in clients:
        c_accts = client_accounts[cid]
        # Target portfolio value per client ($250k - $2.8M)
        base_wealth = rng.uniform(250_000, 2_800_000)

        if cid in breaching_conservatives:
            # Conservative breaching >40% Equity (e.g. 52% Equity, 33% FI, 10% Alt, 5% Cash)
            weights = {"Equity": 0.52, "Fixed Income": 0.33, "Alternatives": 0.10, "Cash": 0.05}
        elif cid in high_equity_clients:
            # Over 60% Equity
            weights = {"Equity": 0.72, "Fixed Income": 0.18, "Alternatives": 0.06, "Cash": 0.04}
        elif rp == "Conservative":
            # Compliant conservative: <= 35% Equity, <= 55% FI
            weights = {"Equity": 0.25, "Fixed Income": 0.50, "Alternatives": 0.10, "Cash": 0.15}
        elif rp == "Moderate":
            weights = {"Equity": 0.52, "Fixed Income": 0.32, "Alternatives": 0.10, "Cash": 0.06}
        else:  # Aggressive
            if rng.random() < 0.55:
                weights = {"Equity": 0.72, "Fixed Income": 0.13, "Alternatives": 0.10, "Cash": 0.05}
            else:
                weights = {"Equity": 0.56, "Fixed Income": 0.22, "Alternatives": 0.17, "Cash": 0.05}

        for snap_idx, snap_date in enumerate(as_of_dates):
            market_mult = 1.0 if snap_idx == 0 else rng.uniform(1.01, 1.05)
            # Allocate across the client's 2 accounts (3 holdings per account = ~600 total)
            # Account 0: Equity + Cash; Account 1: Fixed Income + Alternatives + Equity slice
            acct0, acct1 = c_accts[0], c_accts[1]

            eq_val = base_wealth * weights["Equity"] * market_mult
            fi_val = base_wealth * weights["Fixed Income"] * market_mult
            alt_val = base_wealth * weights["Alternatives"] * market_mult
            cash_val = base_wealth * weights["Cash"] * market_mult

            plan = [
                (acct0, "Equity", eq_val * 0.60),
                (acct0, "Equity", eq_val * 0.40),
                (acct0, "Cash", cash_val),
                (acct1, "Fixed Income", fi_val * 0.65),
                (acct1, "Fixed Income", fi_val * 0.35),
                (acct1, "Alternatives", alt_val),
            ]
            # 6 holdings per client per snapshot -> 50 * 6 * 2 = 600 holdings exact
            for aid, ac, val in plan:
                ticker, price = rng.choice(tickers_by_class[ac])
                qty = round(val / price, 2)
                mv = round(qty * price, 2)
                hid = f"HLD-{h_idx:06d}"
                h_idx += 1
                holdings.append((hid, aid, ticker, ac, qty, mv, snap_date))

    cur.executemany("INSERT INTO holdings VALUES (?, ?, ?, ?, ?, ?, ?)", holdings)

    # Transactions: ~3,000 rows over 2025-01-01 to 2026-12-10
    start_txn = date(2025, 1, 1)
    end_txn = date(2026, 12, 10)
    span_days = (end_txn - start_txn).days

    all_tickers = [t for lst in tickers_by_class.values() for t, _ in lst if t not in ("MMFXX", "VMFXX")]
    txn_types = ["Buy", "Sell", "Dividend", "Deposit", "Withdrawal", "Fee"]
    txn_weights = [0.34, 0.20, 0.18, 0.10, 0.06, 0.12]

    transactions: list[tuple[str, str, str, str, str | None, float]] = []
    for t_idx in range(1, 3001):
        aid = rng.choice(accounts)[0]
        # Ensure strong Q3 2026 (2026-07-01 .. 2026-09-30) representation for "last quarter" queries
        if t_idx <= 450:
            t_date = date(2026, 7, 1) + timedelta(days=rng.randint(0, 91))
        else:
            t_date = start_txn + timedelta(days=rng.randint(0, span_days))

        t_type = rng.choices(txn_types, weights=txn_weights, k=1)[0]
        if t_type in ("Buy", "Sell", "Dividend"):
            ticker = rng.choice(all_tickers)
        else:
            ticker = None

        if t_type == "Fee":
            amount = round(rng.uniform(250.0, 4500.0), 2)
        elif t_type == "Dividend":
            amount = round(rng.uniform(120.0, 3800.0), 2)
        elif t_type in ("Deposit", "Withdrawal"):
            amount = round(rng.uniform(2500.0, 50000.0), 2)
        else:
            amount = round(rng.uniform(1500.0, 45000.0), 2)

        transactions.append((f"TXN-{t_idx:06d}", aid, t_date.isoformat(), t_type, ticker, amount))

    cur.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?)", transactions)
    conn.commit()

    counts = {
        "advisors": cur.execute("SELECT COUNT(*) FROM advisors").fetchone()[0],
        "clients": cur.execute("SELECT COUNT(*) FROM clients").fetchone()[0],
        "accounts": cur.execute("SELECT COUNT(*) FROM accounts").fetchone()[0],
        "holdings": cur.execute("SELECT COUNT(*) FROM holdings").fetchone()[0],
        "transactions": cur.execute("SELECT COUNT(*) FROM transactions").fetchone()[0],
    }
    conn.close()
    return counts


# ---------------------------------------------------------------------------
# 2. Sample PDF generation (10 documents)
# ---------------------------------------------------------------------------

def _styles():
    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "MeridianTitle",
        parent=base["Title"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F2C59"),
        spaceAfter=6,
    )
    meta = ParagraphStyle(
        "MeridianMeta",
        parent=base["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#52606D"),
        spaceAfter=14,
    )
    h2 = ParagraphStyle(
        "MeridianH2",
        parent=base["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#102A43"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "MeridianBody",
        parent=base["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1F2933"),
        spaceAfter=8,
    )
    return {"title": title, "meta": meta, "h2": h2, "body": body}


def _styled_table(rows: list[list[str]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2C59")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD2D9")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _build_pdf(filename: str, title: str, meta_line: str, sections: list[tuple[str, list]]) -> Path:
    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    path = PDFS_DIR / filename
    st = _styles()

    def _on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#616E7C"))
        canvas.drawString(0.75 * inch, 0.45 * inch, f"Meridian Wealth Management | {filename}")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    story = [
        Paragraph(title, st["title"]),
        Paragraph(meta_line, st["meta"]),
    ]
    for heading, blocks in sections:
        story.append(Paragraph(heading, st["h2"]))
        for blk in blocks:
            if isinstance(blk, str):
                story.append(Paragraph(blk, st["body"]))
            else:
                story.append(Spacer(1, 4))
                story.append(blk)
                story.append(Spacer(1, 8))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return path


def generate_sample_pdfs() -> list[Path]:
    created: list[Path] = []

    # 1. Meridian Growth Fund Factsheet
    created.append(
        _build_pdf(
            "meridian_growth_fund_factsheet.pdf",
            "Meridian Growth Fund (Ticker: MGFDX) — Fund Factsheet",
            "Document Type: Fund Factsheet | Effective Date: 2026-10-01 | Asset Class: US Large-Cap Growth Equity",
            [
                (
                    "1. Investment Objective & Strategy",
                    [
                        "The Meridian Growth Fund (MGFDX) seeks long-term capital appreciation by investing at least 80% of its net assets in equity securities of U.S. large-capitalization companies demonstrating durable competitive advantages, strong free cash flow generation, and above-average earnings growth.",
                        "Portfolio managers combine fundamental bottom-up research with disciplined valuation guardrails. The benchmark is the Russell 1000 Growth Index. Suitable for Moderate and Aggressive risk profiles with a 5+ year investment horizon.",
                    ],
                ),
                (
                    "2. Fees & Key Fund Characteristics",
                    [
                        "The Meridian Growth Fund carries a net expense ratio of 0.68% (gross expense ratio 0.74%, with a 0.06% contractual fee waiver in effect through December 31, 2027). There is no front-end or contingent deferred sales load for Meridian advisory clients.",
                        _styled_table(
                            [
                                ["Metric", "Value", "Notes"],
                                ["Ticker / Share Class", "MGFDX (Institutional)", "No-load advisory class"],
                                ["Net Expense Ratio", "0.68%", "Includes 0.06% fee waiver"],
                                ["Gross Expense Ratio", "0.74%", "Management fee 0.58% + Admin 0.16%"],
                                ["Minimum Initial Investment", "$10,000", "Waived for wrapped accounts"],
                                ["Portfolio Turnover (TTM)", "24%", "Low-turnover tax-aware execution"],
                            ],
                            col_widths=[2.0 * inch, 1.8 * inch, 3.0 * inch],
                        ),
                    ],
                ),
                (
                    "3. Top 5 Holdings (as of September 30, 2026)",
                    [
                        _styled_table(
                            [
                                ["Company", "Ticker", "Sector", "Weight (%)"],
                                ["Microsoft Corp.", "MSFT", "Information Technology", "9.4%"],
                                ["NVIDIA Corp.", "NVDA", "Information Technology", "8.1%"],
                                ["Amazon.com Inc.", "AMZN", "Consumer Discretionary", "6.8%"],
                                ["Alphabet Inc.", "GOOGL", "Communication Services", "5.9%"],
                                ["Eli Lilly and Co.", "LLY", "Health Care", "4.7%"],
                            ],
                            col_widths=[2.2 * inch, 1.0 * inch, 2.3 * inch, 1.3 * inch],
                        ),
                    ],
                ),
                (
                    "4. Historical Performance (Annualized Total Return)",
                    [
                        _styled_table(
                            [
                                ["Period", "Meridian Growth Fund (MGFDX)", "Russell 1000 Growth", "Excess Return"],
                                ["Q3 2026", "4.8%", "4.2%", "+0.6%"],
                                ["1-Year", "21.4%", "19.8%", "+1.6%"],
                                ["3-Year Annualized", "16.9%", "15.5%", "+1.4%"],
                                ["5-Year Annualized", "14.2%", "13.1%", "+1.1%"],
                            ],
                            col_widths=[1.6 * inch, 2.0 * inch, 1.8 * inch, 1.4 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 2. Meridian Core Bond Fund Factsheet
    created.append(
        _build_pdf(
            "meridian_core_bond_fund_factsheet.pdf",
            "Meridian Core Bond Fund (Ticker: MCBFX) — Fund Factsheet",
            "Document Type: Fund Factsheet | Effective Date: 2026-10-01 | Asset Class: Investment-Grade Fixed Income",
            [
                (
                    "1. Investment Objective & Strategy",
                    [
                        "The Meridian Core Bond Fund (MCBFX) seeks current income and capital preservation by investing primarily in investment-grade U.S. Treasury, agency mortgage-backed, and corporate debt securities. Effective duration is actively managed within +/- 1.5 years of the Bloomberg U.S. Aggregate Bond Index.",
                        "At least 85% of portfolio holdings carry credit ratings of BBB- / Baa3 or higher. Suitable as a core fixed income anchor for Conservative, Moderate, and Aggressive client portfolios.",
                    ],
                ),
                (
                    "2. Fees & Yield Profile",
                    [
                        "The Meridian Core Bond Fund net expense ratio is 0.42%, reflecting institutional custody and active credit research. 30-Day SEC Yield stood at 4.65% as of September 30, 2026, with an effective portfolio duration of 5.8 years.",
                        _styled_table(
                            [
                                ["Attribute", "Value", "Benchmark (BBG US Agg)"],
                                ["Net Expense Ratio", "0.42%", "N/A"],
                                ["30-Day SEC Yield", "4.65%", "4.38%"],
                                ["Effective Duration", "5.8 years", "6.1 years"],
                                ["Average Credit Quality", "AA-", "AA"],
                            ],
                            col_widths=[2.2 * inch, 2.2 * inch, 2.4 * inch],
                        ),
                    ],
                ),
                (
                    "3. Sector Allocation & Top Issuers",
                    [
                        _styled_table(
                            [
                                ["Sector / Issuer", "Allocation (%)", "Avg Rating"],
                                ["U.S. Treasuries", "38.5%", "AA+"],
                                ["Agency MBS (FNMA / FHLMC)", "26.0%", "AA+"],
                                ["Investment-Grade Corporates", "28.5%", "A-"],
                                ["Asset-Backed & Cash Equivalents", "7.0%", "AAA"],
                            ],
                            col_widths=[3.0 * inch, 1.9 * inch, 1.9 * inch],
                        ),
                    ],
                ),
                (
                    "4. Historical Performance",
                    [
                        _styled_table(
                            [
                                ["Period", "Meridian Core Bond (MCBFX)", "BBG US Aggregate", "Excess Return"],
                                ["Q3 2026", "2.9%", "2.6%", "+0.3%"],
                                ["1-Year", "6.8%", "6.1%", "+0.7%"],
                                ["3-Year Annualized", "4.4%", "3.9%", "+0.5%"],
                                ["5-Year Annualized", "2.1%", "1.6%", "+0.5%"],
                            ],
                            col_widths=[1.7 * inch, 1.9 * inch, 1.8 * inch, 1.4 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 3. Meridian Income & Balanced Fund Factsheet
    created.append(
        _build_pdf(
            "meridian_income_balanced_fund_factsheet.pdf",
            "Meridian Income & Balanced Fund (Ticker: MIBFX) — Fund Factsheet",
            "Document Type: Fund Factsheet | Effective Date: 2026-10-01 | Asset Class: Multi-Asset Balanced",
            [
                (
                    "1. Investment Objective",
                    [
                        "The Meridian Income & Balanced Fund (MIBFX) seeks a balanced combination of steady income and moderate capital growth through a strategic allocation of approximately 55% dividend-paying equities and 45% investment-grade fixed income.",
                    ],
                ),
                (
                    "2. Fees & Portfolio Snapshot",
                    [
                        "Net expense ratio is 0.55% (gross 0.60%). Distributions are paid quarterly.",
                        _styled_table(
                            [
                                ["Top Holdings", "Asset Class", "Weight (%)"],
                                ["U.S. Treasury Notes 4.25% 2031", "Fixed Income", "7.2%"],
                                ["JPMorgan Chase & Co.", "Equity", "3.8%"],
                                ["Johnson & Johnson", "Equity", "3.4%"],
                                ["Procter & Gamble Co.", "Equity", "3.1%"],
                                ["FNMA 30Y 5.0% Pool", "Fixed Income", "5.5%"],
                            ],
                            col_widths=[3.0 * inch, 2.0 * inch, 1.8 * inch],
                        ),
                    ],
                ),
                (
                    "3. Performance Summary",
                    [
                        _styled_table(
                            [
                                ["Period", "MIBFX Return", "55/45 Blended Benchmark"],
                                ["Q3 2026", "3.7%", "3.4%"],
                                ["1-Year", "12.9%", "12.1%"],
                                ["3-Year Annualized", "9.6%", "9.0%"],
                            ],
                            col_widths=[2.0 * inch, 2.4 * inch, 2.4 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 4. Meridian Real Assets Fund Factsheet
    created.append(
        _build_pdf(
            "meridian_real_assets_fund_factsheet.pdf",
            "Meridian Real Assets Fund (Ticker: MRAFX) — Fund Factsheet",
            "Document Type: Fund Factsheet | Effective Date: 2026-10-01 | Asset Class: Alternatives / Real Assets",
            [
                (
                    "1. Investment Objective",
                    [
                        "The Meridian Real Assets Fund (MRAFX) seeks inflation-hedged total return and portfolio diversification via listed infrastructure, commercial REITs, commodities, and natural resource equities.",
                    ],
                ),
                (
                    "2. Fees & Top Holdings",
                    [
                        "The fund carries a net expense ratio of 0.89%. Recommended maximum portfolio allocation is 15% for Moderate clients and 20% for Aggressive clients, subject to Meridian's Concentration Policy.",
                        _styled_table(
                            [
                                ["Holding / Sleeve", "Sub-Asset Class", "Weight (%)"],
                                ["Prologis Inc. (PLD)", "Industrial REITs", "6.4%"],
                                ["SPDR Gold Shares (GLD)", "Precious Metals", "8.2%"],
                                ["NextEra Energy Partners", "Infrastructure", "5.1%"],
                                ["American Tower Corp. (AMT)", "Digital Infrastructure REIT", "4.9%"],
                            ],
                            col_widths=[2.8 * inch, 2.2 * inch, 1.8 * inch],
                        ),
                    ],
                ),
                (
                    "3. Performance Table",
                    [
                        _styled_table(
                            [
                                ["Period", "MRAFX Return", "Blended Real Assets Index"],
                                ["Q3 2026", "4.1%", "3.6%"],
                                ["1-Year", "11.3%", "10.2%"],
                                ["3-Year Annualized", "7.8%", "7.1%"],
                            ],
                            col_widths=[2.0 * inch, 2.4 * inch, 2.4 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 5. Quarterly Market Outlook
    created.append(
        _build_pdf(
            "quarterly_market_outlook_q4_2026.pdf",
            "Meridian Wealth — Q4 2026 Quarterly Market Outlook",
            "Document Type: Market Outlook | Effective Date: 2026-10-05 | Author: Meridian Investment Committee",
            [
                (
                    "1. Executive Macro Summary",
                    [
                        "Global economic growth entered Q4 2026 on a resilient but moderating trajectory. Headline inflation has stabilized near 2.4% in the United States, enabling central banks to shift from restrictive policy toward a measured neutral stance. Meridian favors balanced risk exposure, disciplined quality tilt in equities, and locking in intermediate-duration yields in fixed income.",
                    ],
                ),
                (
                    "2. Fixed Income Outlook",
                    [
                        "Our fixed income outlook for Q4 2026 and early 2027 is constructive. With starting investment-grade yields remaining attractive (4.5% to 5.2% across core bond portfolios) and policy rates gradually easing, intermediate-duration bonds (5 to 7 years) offer both compelling carry and asymmetric upside protection if growth slows.",
                        "Key Fixed Income Recommendations: (1) Extend duration gradually from short cash instruments toward intermediate core bonds such as the Meridian Core Bond Fund (MCBFX); (2) Overweight high-quality investment-grade corporates and agency mortgage-backed securities (MBS), where spreads compensate well for minimal default risk; (3) Remain selective and underweight high-yield credit, as tight spreads leave little cushion for earnings volatility; (4) Keep municipal bonds for high-tax-bracket brokerage clients.",
                    ],
                ),
                (
                    "3. Equity & Alternatives Outlook",
                    [
                        "In U.S. equities, earnings growth has broadened beyond mega-cap technology into industrials, health care, and financials. We maintain a neutral overall equity weight with a quality growth bias. In alternatives, real assets and gold continue to serve as effective diversifiers against fiscal deficit and geopolitical tail risks.",
                        _styled_table(
                            [
                                ["Asset Class", "Tactical View", "Key Rationale"],
                                ["U.S. Large-Cap Equity", "Neutral", "Quality earnings support; valuations full"],
                                ["Fixed Income (Intermediate IG)", "Overweight", "Attractive 4.5%-5.2% yield + rate-cut cushion"],
                                ["High-Yield Credit", "Underweight", "Tight credit spreads; prefer quality IG"],
                                ["Alternatives / Real Assets", "Neutral / Modest OW", "Inflation & geopolitical tail-risk hedge"],
                                ["Cash / Money Market", "Underweight", "Reinvestment risk as short-term rates ease"],
                            ],
                            col_widths=[2.2 * inch, 1.6 * inch, 3.0 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 6. Portfolio Concentration Policy
    created.append(
        _build_pdf(
            "concentration_policy.pdf",
            "Meridian Wealth — Portfolio Concentration & Asset Allocation Policy",
            "Document Type: Compliance Policy | Effective Date: 2026-01-15 | Policy ID: COMP-POL-04",
            [
                (
                    "1. Purpose & Scope",
                    [
                        "This policy establishes binding portfolio diversification and asset-class concentration thresholds for all Meridian Wealth client households across combined Brokerage, IRA, Roth IRA, and Trust accounts. Compliance monitoring is calculated using the latest portfolio valuation date (as_of_date) across all holdings held by a client.",
                    ],
                ),
                (
                    "2. Hard Concentration Limits (All Clients)",
                    [
                        "Single Asset Class Cap: No client portfolio may hold more than 60% of its total market value in any single asset class (Equity, Fixed Income, Alternatives, or Cash), unless an explicit written concentration waiver is signed by both the Chief Investment Officer and Chief Compliance Officer.",
                        "Single Security Cap: No individual stock or single non-diversified security may exceed 15% of total client portfolio market value.",
                    ],
                ),
                (
                    "3. Risk Profile Equity Limits",
                    [
                        "In addition to the 60% single-asset-class ceiling, client portfolios must adhere to risk-profile-specific maximum Equity exposure limits:",
                        "Conservative Clients: Maximum 40% Equity exposure. Conservative portfolios exceeding 40% Equity (or exceeding 60% in any single asset class) are in immediate breach of the Concentration Policy and require advisor remediation within 15 business days.",
                        "Moderate Clients: Maximum 60% Equity exposure (subject to the standard 60% single-asset-class limit; exceptions up to 65% require documented suitability sign-off).",
                        "Aggressive Clients: Up to 60% standard single-asset-class limit applies unless an Aggressive Growth Concentration Addendum is on file, which permits up to 85% Equity.",
                        _styled_table(
                            [
                                ["Risk Profile", "Max Equity (%)", "Max Any Single Asset Class (%)", "Remediation SLA"],
                                ["Conservative", "40%", "60%", "15 business days"],
                                ["Moderate", "60%", "60%", "20 business days"],
                                ["Aggressive", "60% (85% w/ addendum)", "60% (85% w/ addendum)", "30 business days"],
                            ],
                            col_widths=[1.4 * inch, 1.8 * inch, 2.2 * inch, 1.4 * inch],
                        ),
                    ],
                ),
                (
                    "4. Breach Detection & Escalation",
                    [
                        "Weekly automated compliance checks evaluate client-level asset class weights: SUM(market_value for asset_class) / SUM(total client market_value). Advisors must contact breaching clients to propose rebalancing trades or obtain a formal policy exception.",
                    ],
                ),
            ],
        )
    )

    # 7. Fee Schedule
    created.append(
        _build_pdf(
            "fee_schedule.pdf",
            "Meridian Wealth — Advisory & Account Fee Schedule",
            "Document Type: Fee Schedule | Effective Date: 2026-01-01 | Document ID: FEE-2026-A",
            [
                (
                    "1. Assets Under Management (AUM) Advisory Fee Tiers",
                    [
                        "Meridian Wealth charges a tiered annual advisory fee billed quarterly in arrears based on household AUM on the quarter-end valuation date. Proprietary Meridian mutual funds waive external management overlap via institutional share classes.",
                        _styled_table(
                            [
                                ["Household AUM Tier", "Annual Advisory Fee", "Quarterly Equivalent"],
                                ["First $1,000,000", "1.00%", "0.250%"],
                                ["$1,000,001 to $3,000,000", "0.80%", "0.200%"],
                                ["$3,000,001 to $10,000,000", "0.60%", "0.150%"],
                                ["Above $10,000,000", "0.45%", "0.1125%"],
                            ],
                            col_widths=[2.4 * inch, 2.2 * inch, 2.2 * inch],
                        ),
                    ],
                ),
                (
                    "2. Account Maintenance & Transaction Fees",
                    [
                        "Online equity and ETF trades in advisory accounts carry $0 commission. Outgoing wire transfers are $25 per wire (waived for households above $2M AUM). Trust administration carries a $500 annual custodial fee unless total Trust assets exceed $1,000,000.",
                    ],
                ),
            ],
        )
    )

    # 8. KYC & Suitability Policy
    created.append(
        _build_pdf(
            "kyc_suitability_policy.pdf",
            "Meridian Wealth — KYC, AML & Client Suitability Policy",
            "Document Type: Compliance Policy | Effective Date: 2026-03-01 | Policy ID: COMP-KYC-02",
            [
                (
                    "1. Know Your Customer (KYC) Onboarding Standards",
                    [
                        "Before opening any Brokerage, IRA, Roth IRA, or Trust account, advisors must collect verified government photo ID, tax identification number, source-of-wealth attestation, and beneficiary designations. Enhanced Due Diligence (EDD) is mandatory for Trust accounts exceeding $2,500,000.",
                    ],
                ),
                (
                    "2. Risk Profile Assignment & Annual Suitability Review",
                    [
                        "Every client is assigned one of three formal risk profiles—Conservative, Moderate, or Aggressive—based on time horizon, liquidity needs, income stability, and drawdown tolerance. Advisors must conduct and document a suitability review at least once every 12 months, or within 30 days of a major life event.",
                        _styled_table(
                            [
                                ["Risk Profile", "Typical Horizon", "Primary Objective", "Max Drawdown Tolerance"],
                                ["Conservative", "1–4 years", "Capital preservation & income", "5% – 10%"],
                                ["Moderate", "4–8 years", "Balanced growth & income", "10% – 18%"],
                                ["Aggressive", "8+ years", "Long-term capital appreciation", "20% – 30%+"],
                            ],
                            col_widths=[1.3 * inch, 1.3 * inch, 2.4 * inch, 1.8 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 9. Product Guide: Retirement Accounts
    created.append(
        _build_pdf(
            "product_guide_retirement_accounts.pdf",
            "Meridian Wealth — Product Guide: IRA & Roth IRA Accounts",
            "Document Type: Product Guide | Effective Date: 2026-02-01 | Guide ID: PG-RET-2026",
            [
                (
                    "1. Overview of Retirement Account Solutions",
                    [
                        "Meridian Wealth offers Traditional IRA and Roth IRA custody solutions integrated directly with our advisory platform. Both account types support investments in Meridian mutual funds, ETFs, individual equities, and investment-grade bonds.",
                    ],
                ),
                (
                    "2. Traditional IRA vs. Roth IRA Comparison (2026 Limits)",
                    [
                        _styled_table(
                            [
                                ["Feature", "Traditional IRA", "Roth IRA"],
                                ["Tax Treatment of Contributions", "Potentially tax-deductible", "After-tax (non-deductible)"],
                                ["Qualified Withdrawals", "Taxed as ordinary income", "100% tax-free (age 59.5+ & 5-yr rule)"],
                                ["2026 Annual Contribution Limit", "$7,500 ($8,600 age 50+)", "$7,500 ($8,600 age 50+)"],
                                ["Required Minimum Distributions", "Required starting age 73", "None during owner's lifetime"],
                            ],
                            col_widths=[2.2 * inch, 2.3 * inch, 2.3 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    # 10. Product Guide: Trust & Brokerage
    created.append(
        _build_pdf(
            "product_guide_trust_estate.pdf",
            "Meridian Wealth — Product Guide: Trust & Taxable Brokerage Solutions",
            "Document Type: Product Guide | Effective Date: 2026-02-01 | Guide ID: PG-TRB-2026",
            [
                (
                    "1. Taxable Brokerage Accounts",
                    [
                        "Meridian Taxable Brokerage accounts provide flexible liquidity, tax-loss harvesting automation, and direct municipal bond ladders for clients seeking after-tax wealth accumulation without retirement distribution restrictions.",
                    ],
                ),
                (
                    "2. Revocable & Irrevocable Trust Accounts",
                    [
                        "Meridian Trust accounts support estate continuity, grantor-directed distribution rules, and multi-generational wealth transfer. Trustees receive consolidated quarterly performance reporting and dedicated compliance oversight.",
                        _styled_table(
                            [
                                ["Account Type", "Primary Use Case", "Tax-Loss Harvesting", "Estate / Beneficiary Control"],
                                ["Brokerage", "Flexible liquidity & taxable growth", "Automated daily", "TOD designation"],
                                ["Trust", "Estate planning & asset protection", "Available for grantor trusts", "Full trust indenture governance"],
                            ],
                            col_widths=[1.3 * inch, 2.2 * inch, 1.7 * inch, 1.6 * inch],
                        ),
                    ],
                ),
            ],
        )
    )

    return created


def main() -> None:
    counts = generate_sqlite_db()
    pdfs = generate_sample_pdfs()
    print("SQLite DB generated:", DB_PATH)
    for table, count in counts.items():
        print(f"  {table}: {count} rows")
    print(f"Generated {len(pdfs)} PDFs in {PDFS_DIR}:")
    for p in pdfs:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
