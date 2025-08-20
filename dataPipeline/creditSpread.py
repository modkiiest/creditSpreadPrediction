import pandas as pd
import numpy as np
from datetime import datetime
from pymongo import MongoClient
import wrds
import logging
from tqdm import tqdm

#logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('wrds_data_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class WRDSCreditSpreadLoader:
    def __init__(self, wrds_username, mongo_uri="mongodb://localhost:27017/"):
        self.mongo_client = MongoClient(mongo_uri)
        self.db = self.mongo_client["credit_spread_analysis"]
        self._create_collections()
        self.wrds_conn = wrds.Connection(wrds_username=wrds_username)

    def _create_collections(self):
        self.db.credit_spreads.create_index([("ticker", 1), ("date", -1)])
        self.db.credit_spreads.create_index("cusip")
        self.db.treasury_rates.create_index([("date", 1), ("maturity", 1)])

    def fetch_treasury_rates(self, start_date="2024-01-01", end_date="2025-07-31"):
        end_date = end_date or datetime.today().strftime("%Y-%m-%d")
        logger.info(f"Fetching Treasury rates from {start_date} to {end_date}")
        query = f"""
                SELECT mcaldt AS date, tmyld AS rate_10y
                FROM crsp.tfz_mth
                WHERE mcaldt BETWEEN '{start_date}' AND '{end_date}'
                ORDER BY mcaldt
                """
        df = self.wrds_conn.raw_sql(query)
        if df.empty:
            logger.warning("No Treasury rates found in CRSP TFZ_MTH")
            return pd.DataFrame()
        df['date'] = pd.to_datetime(df['date'])
        df['rate_10y'] = pd.to_numeric(df['rate_10y'], errors='coerce')
        treasury_rates = []
        for _, row in df.iterrows():
            date = row['date']
            rate_10y = row['rate_10y']
            if pd.isna(rate_10y):
                continue
            # generate maturity level bond curves
            treasury_rates.extend([
            {"date": date, "maturity": "3Y", "rate": round(rate_10y - 0.50, 4)},
            {"date": date, "maturity": "5Y", "rate": round(rate_10y - 0.25, 4)},
            {"date": date, "maturity": "10Y", "rate": round(rate_10y, 4)},
            {"date": date, "maturity": "30Y", "rate": round(rate_10y + 0.50, 4)},
            ])
        if treasury_rates:
            self.db.treasury_rates.delete_many({})
            self.db.treasury_rates.insert_many(treasury_rates)
            logger.info(f"Stored {len(treasury_rates)} Treasury rates")
        return pd.DataFrame(treasury_rates)


    def fetch_corporate_bond_yields(self, tickers, start_date="2024-01-01", end_date="2025-07-31"):
        logger.info(f"Fetching TRACE bond yields for {len(tickers)} tickers")
        all_df = []
        df = self.wrds_conn.raw_sql("SELECT * FROM trace.trace_names LIMIT 5;")
        print(df.columns.tolist())
        print(df.head())
        for ticker in tqdm(tickers):
            query = f"""
            SELECT 
                n.company_symbol AS ticker,
                e.cusip_id AS cusip,
                e.trd_exctn_dt AS date,
                e.yld_pt AS yield,
                e.rptd_pr AS price,
                e.entrd_vol_qt AS amount,
                n.end_date
            FROM trace.trace_enhanced AS e
            LEFT JOIN trace.trace_names AS n
                ON e.cusip_id = n.cusip_id
            WHERE 
                n.company_symbol = '{ticker}'
                AND e.trd_exctn_dt BETWEEN '{start_date}' AND '{end_date}'
                AND e.yld_pt IS NOT NULL
            ORDER BY n.company_symbol, e.trd_exctn_dt
            """
            df = self.wrds_conn.raw_sql(query)
            if df.empty:
                continue

            df["date"] = pd.to_datetime(df["date"])
            df["maturity_date"] = pd.to_datetime(df["end_date"])
            df["years_to_maturity"] = ((df["maturity_date"] - df["date"]).dt.days / 365.25)
            df["maturity"] = pd.cut(
                df["years_to_maturity"],
                bins=[0, 3, 7, 10, 100],
                labels=["3Y", "5Y", "10Y", "30Y"]
            )
            all_df.append(df)

        return pd.concat(all_df, ignore_index=True) if all_df else pd.DataFrame()

    def calculate_spreads(self, bond_df):
        """Merge with Treasury curve and compute credit spreads"""
        if bond_df.empty:
            return pd.DataFrame()

        logger.info("Calculating credit spreads...")
        treasury_df = pd.DataFrame(list(self.db.treasury_rates.find({})))
        treasury_df["date"] = pd.to_datetime(treasury_df["date"])

        spreads = []
        for _, bond in tqdm(bond_df.iterrows(), total=len(bond_df)):
            maturity = bond["maturity"]
            if pd.isna(maturity):
                continue
            bond_date = pd.to_datetime(bond["date"])
            t_curve = treasury_df[treasury_df["maturity"] == maturity]
            valid_t = t_curve[t_curve["date"] <= bond_date]
            if valid_t.empty:
                continue
            nearest_row = valid_t.sort_values("date", ascending=False).iloc[0]
            spread_bps = (bond["yield"] - nearest_row["rate"]) * 100

            spreads.append({
                "ticker": bond["ticker"],
                "date": bond["date"],
                "maturity": bond["maturity"],
                "bond_yield": bond["yield"],
                "treasury_yield": nearest_row["rate"],
                "spread": spread_bps,
                "amount": bond["amount"],
                "cusip": bond["cusip"],
                "coupon": bond.get("coupon", None),
                "price": bond["price"],
                "years_to_maturity": bond["years_to_maturity"]
            })

        df = pd.DataFrame(spreads)
        return df

    def store_spreads(self, spread_df):
        if spread_df.empty:
            logger.warning("No spreads to store")
            return 0
        spread_df["date"] = pd.to_datetime(spread_df["date"])
        result = self.db.credit_spreads.insert_many(spread_df.to_dict("records"))
        logger.info(f"Stored {len(result.inserted_ids)} credit spreads")
        return len(result.inserted_ids)

    def run_pipeline(self, tickers, start_date="2024-01-01", end_date="2025-07-31"):
        try:
            self.fetch_treasury_rates(start_date, end_date)
            bond_df = self.fetch_corporate_bond_yields(tickers, start_date, end_date)
            if bond_df.empty:
                logger.warning("No corporate bond yields fetched")
                return False
            spread_df = self.calculate_spreads(bond_df)
            self.store_spreads(spread_df)
            return spread_df  # Now returns data for model use
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
            return pd.DataFrame()

    def close(self):
        self.wrds_conn.close()
        self.mongo_client.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Load tickers from CSV
    try:
        tickers = pd.read_csv("tickers.csv")["ticker"].dropna().unique().tolist()
        if not tickers:
            raise ValueError("Ticker list is empty. Please check tickers.csv.")
    except FileNotFoundError:
        raise FileNotFoundError("tickers.csv not found. Please place it in the same directory.")
    except KeyError:
        raise KeyError("tickers.csv must contain a column named 'ticker'.")

    # WRDS username
    wrds_user = "your_wrds_username"  # TODO: replace with your WRDS username

    # Create pipeline instance
    loader = WRDSCreditSpreadLoader(wrds_username=wrds_user)

    # Run pipeline
    start_date = "2024-01-01"
    end_date = "2025-07-31"
    spread_df = loader.run_pipeline(tickers, start_date=start_date, end_date=end_date)

    if not spread_df.empty:
        logging.info(f"Pipeline completed successfully with {len(spread_df)} spreads")
        # Save local copy for model training
        spread_df.to_csv("credit_spreads_output_advanced.csv", index=False)
        logging.info("Saved spreads to credit_spreads_output.csv")
    else:
        logging.warning("No spreads generated.")

    loader.close()