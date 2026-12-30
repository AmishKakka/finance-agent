import json
import re
import time
import urllib.request
import yfinance as yf
import polars as pl
from sec_edgar import USER_AGENT
print("import successful!!!")


data_points = ['symbol', 'shortName', 'currency', 'previousClose', 'open', 'dayLow', 'dayHigh', 'regularMarketPreviousClose',
               'regularMarketOpen', 'regularMarketDayLow', 'regularMarketDayHigh', 'dividendRate', 'dividendYield',
              'fiveYearAvgDividendYield', 'beta', 'trailingPE', 'forwardPE', 'volume',  'marketCap',
              'fiftyTwoWeekLow', 'fiftyTwoWeekHigh', 'priceToSalesTrailing12Months', 'fiftyDayAverage', 
              'twoHundredDayAverage', 'profitMargins', 'bookValue', 'priceToBook', 'earningsQuarterlyGrowth', 
              'netIncomeToCommon', 'trailingEps', 'forwardEps', 'enterpriseToRevenue', 'enterpriseToEbitda', '52WeekChange',
              'ebitda', 'totalDebt', 'quickRatio', 'currentRatio', 'totalRevenue', 'debtToEquity', 'revenuePerShare', 'returnOnAssets', 
              'returnOnEquity', 'grossProfits', 'freeCashflow', 'operatingCashflow', 'earningsGrowth', 'revenueGrowth', 'grossMargins', 
              'ebitdaMargins', 'operatingMargins', 'trailingPegRatio']


def formatDatatoFile(data:list[list]):
    '''
    This function formats the data fetched from the API and saves it to a csv file.
    It does data cleaning and formatting.
    
    **Arguments**:
            data: Data fetched in list format from each company.
    '''
    df = pl.DataFrame(data)
    df = df.drop_nulls(subset=["symbol"])
    df = df.fill_null(0.0)
    df = df.rename({col: col.capitalize() for col in df.columns})

    # Scale and convert percentages using with_columns
    df = df.with_columns([
        (pl.col("Marketcap") / 1e8).alias("Marketcap"),           # in 100 millions
        (pl.col("Totalrevenue") / 1e8).alias("Totalrevenue"),
        (pl.col("Grossprofits") / 1e8).alias("Grossprofits"),
        (pl.col("Freecashflow") / 1e8).alias("Freecashflow"),
        (pl.col("Operatingcashflow") / 1e8).alias("Operatingcashflow"),

        (pl.col("Returnonequity") * 100).alias("Returnonequity"),   # in percentages
        (pl.col("Earningsgrowth") * 100).alias("Earningsgrowth"),
        (pl.col("Revenuegrowth") * 100).alias("Revenuegrowth"),
        (pl.col("Profitmargins") * 100).alias("Profitmargins"),
        (pl.col("Ebitdamargins") * 100).alias("Ebitdamargins"),
    ])

    # Filter out invalid currency rows
    df = df.filter(pl.col("Currency") != "0.0")
    # Round to 2 decimal places
    df = df.with_columns([pl.col(c).round(2) for c in df.columns if df.schema[c] in (pl.Float64, pl.Float32)])

    # Drop duplicates based on Symbol
    df = df.unique(subset=["Symbol"], keep="first")
    df.write_csv("stocksData.csv")
    print("Saved data to csv file.")

def download_data(stocks):
    '''
        **Arguments**:
            stocks: List of stock tickers to download data for
    '''
    data = []
    stk = yf.Tickers(" ".join(stocks))
    for ticker in stocks:
        try:
            stock_info = stk.tickers[ticker].info
            row = {key: stock_info.get(key, None) for key in data_points}
            data.append(row)
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")
    print(f"Done fetching data for {len(data)} stocks.")
    
    # The data we need :- 
    stocksData = [i for i in data if i!=None]
    formatDatatoFile(stocksData)

SEC_EXCHANGE_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
SUPPORTED_EXCHANGES = {"Nasdaq", "NYSE"}
VALID_SYMBOL_RE = re.compile(r"^[A-Z]+(-[A-Z])?$")
EXCLUDED_SUFFIXES = ("-P", "-U", "-W", "-R")


def saveTickers():
    '''
        Fetches NASDAQ and NYSE listed companies from SEC EDGAR and saves them to ticker.csv.
    '''
    request = urllib.request.Request(
        SEC_EXCHANGE_TICKERS_URL,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    fields = payload.get("fields") or []
    ticker_idx = fields.index("ticker")
    name_idx = fields.index("name")
    exchange_idx = fields.index("exchange")

    rows = []
    for item in payload.get("data") or []:
        if item[exchange_idx] not in SUPPORTED_EXCHANGES:
            continue
        symbol = (item[ticker_idx] or "").strip().upper()
        name = (item[name_idx] or "").strip()
        if not symbol or not name:
            continue
        if not VALID_SYMBOL_RE.match(symbol) or symbol.endswith(EXCLUDED_SUFFIXES):
            continue
        rows.append({"Symbol": symbol, "Security Name": name})

    combined = (
        pl.DataFrame(rows)
        .unique(subset=["Symbol"], keep="first")
        .sort("Symbol")
    )
    combined.write_csv("ticker.csv")
    return True

def fetchTickers() -> pl.DataFrame:
    return pl.read_csv("ticker.csv")


# ----------------------------------------------------------------------- #
if __name__ == "__main__":
    print(saveTickers())
