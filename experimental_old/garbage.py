'''#Data Collection - 0

intraday_ext = pd.DataFrame()

for sli in slices:
    k=0
    for symbol in symbols:
        if k==5:
            time.sleep(60)
            k = 0
        else:
            CSV_URL = f'https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY_EXTENDED&symbol={symbol}&interval={interval}&slice={sli}&apikey={apikey}'
            
            with requests.Session() as s:
                download = s.get(CSV_URL)
                decoded_content = download.content.decode('utf-8')
                cr = csv.reader(decoded_content.splitlines(), delimiter=',')
                
                datalist = list(cr)
                
            df = pd.DataFrame(datalist[1:], columns=datalist[0])
            df['symbol'] = symbol
            intraday_ext = pd.concat([intraday_ext, df], axis=0)
            
            print(f"DATA SHAPE SO FAR: {intraday_ext.shape}")
            print(f"DATA POINTS: {intraday_ext.symbol.value_counts()}")
            k += 1'''


slices = [
    'year1month1',
    'year1month2',
    'year1month3',
    'year1month4',
    'year1month5',
    'year1month6',
    'year1month7',
    'year1month8',
    'year1month9',
    'year1month10',
    'year1month11',
    'year1month12',
    'year2month1',
    'year2month2',
    'year2month3',
    'year2month4',
    'year2month5',
    'year2month6',
    'year2month7',
    'year2month8',
    'year2month9',
    'year2month10',
    'year2month11',
    'year2month12'
]