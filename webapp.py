from flask import Flask, render_template, request
import yfinance as yf
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import plotly.graph_objects as go
import plotly.io as pio

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])

def home():

    prediction = None
    recommendation = None
    current_price = None
    ticker = None
    graph_html = None
    logo = None
    accuracy = None

    if request.method == 'POST':

        ticker = request.form['ticker']

        stock = yf.Ticker(ticker)

        data = stock.history(period="3mo")

        data = data[['Open', 'High', 'Low', 'Close']]

        data['Days'] = np.arange(len(data))

        X = data[['Days']]

        y = data['Close']

        # MACHINE LEARNING MODEL

        model = LinearRegression()

        model.fit(X, y)

        # ACCURACY

        predictions = model.predict(X)

        accuracy = round(
            r2_score(y, predictions) * 100,
            2
        )

        # FUTURE PREDICTION

        future_days = np.arange(
            len(data),
            len(data) + 7
        ).reshape(-1,1)

        future_predictions = model.predict(future_days)

        prediction = round(
            future_predictions[-1],
            2
        )

        current_price = round(
            y.iloc[-1],
            2
        )

        # BUY / SELL

        if prediction > current_price:
            recommendation = "BUY 📈"
        else:
            recommendation = "SELL 📉"

        # CANDLESTICK GRAPH

        fig = go.Figure()

        fig.add_trace(

            go.Candlestick(

                x=data.index,

                open=data['Open'],

                high=data['High'],

                low=data['Low'],

                close=data['Close'],

                name='Stock'
            )
        )

        # Future prediction line

        future_x = np.arange(
            len(data),
            len(data) + 7
        )

        fig.add_trace(

            go.Scatter(

                x=future_x,

                y=future_predictions,

                mode='lines+markers',

                name='Prediction'
            )
        )

        fig.update_layout(

            template='plotly_dark',

            title=f"{ticker} Stock Analysis",

            xaxis_title='Days',

            yaxis_title='Price',

            height=600
        )

        graph_html = pio.to_html(
            fig,
            full_html=False
        )

        # COMPANY LOGOS

        logos = {

            "AAPL":"https://upload.wikimedia.org/wikipedia/commons/f/fa/Apple_logo_black.svg",

            "TSLA":"https://upload.wikimedia.org/wikipedia/commons/b/bd/Tesla_Motors.svg",

            "GOOG":"https://upload.wikimedia.org/wikipedia/commons/2/2f/Google_2015_logo.svg",

            "MSFT":"https://upload.wikimedia.org/wikipedia/commons/4/44/Microsoft_logo.svg",

            "AMZN":"https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg",

            "TCS.NS":"https://upload.wikimedia.org/wikipedia/commons/8/8e/Tata_logo.svg",

            "INFY.NS":"https://upload.wikimedia.org/wikipedia/commons/9/95/Infosys_logo.svg",

            "RELIANCE.NS":"https://upload.wikimedia.org/wikipedia/commons/7/79/Reliance_Industries_Logo.svg"
        }

        logo = logos.get(

            ticker,

            "https://cdn-icons-png.flaticon.com/512/3135/3135715.png"
        )

    return render_template(

        'index.html',

        prediction=prediction,

        recommendation=recommendation,

        current_price=current_price,

        ticker=ticker,

        graph_html=graph_html,

        logo=logo,

        accuracy=accuracy
    )

if __name__ == '__main__':

    app.run(debug=True)