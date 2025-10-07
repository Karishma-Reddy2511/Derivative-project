import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
import math

# ===================== Option Pricing Models ===================== #
def bs_price(S, K, r, sigma, T, option='call'):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option=='call':
        price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    return price

def bs_greeks(S,K,r,sigma,T,option='call'):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    Delta = norm.cdf(d1) if option=='call' else -norm.cdf(-d1)
    Gamma = pdf_d1/(S*sigma*np.sqrt(T))
    Theta = (-S*pdf_d1*sigma/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)
             if option=='call' else
             -S*pdf_d1*sigma/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2))
    Vega = S*pdf_d1*np.sqrt(T)
    Rho = K*T*np.exp(-r*T)*(norm.cdf(d2) if option=='call' else -norm.cdf(-d2))
    return Delta,Gamma,Theta,Vega,Rho

def binomial_option(S, K, r, sigma, T, steps=100, option='call'):
    dt = T/steps
    u = math.exp(sigma*math.sqrt(dt))
    d = 1/u
    p = (math.exp(r*dt)-d)/(u-d)
    ST = np.array([S*(u**(steps-i))*(d**i) for i in range(steps+1)])
    if option=='call':
        option_val = np.maximum(ST-K,0)
    else:
        option_val = np.maximum(K-ST,0)
    for j in range(steps-1,-1,-1):
        for i in range(j+1):
            option_val[i] = np.exp(-r*dt)*(p*option_val[i]+(1-p)*option_val[i+1])
    return option_val[0]

def binomial_greeks(S,K,r,sigma,T,steps=100,option='call'):
    dS = 1
    dT = 1/365
    dSigma = 0.01
    dR = 0.01
    price = binomial_option(S,K,r,sigma,T,steps,option)
    delta = (binomial_option(S+dS,K,r,sigma,T,steps,option)-binomial_option(S-dS,K,r,sigma,T,steps,option))/(2*dS)
    gamma = (binomial_option(S+dS,K,r,sigma,T,steps,option)-2*price+binomial_option(S-dS,K,r,sigma,T,steps,option))/(dS**2)
    theta = (binomial_option(S,K,r,sigma,T-dT,steps,option)-price)/dT
    vega = (binomial_option(S,K,r,sigma+dSigma,T,steps,option)-price)/dSigma
    rho = (binomial_option(S,K,r+dR,sigma,T,steps,option)-price)/dR
    return delta,gamma,theta,vega,rho

# ===================== Streamlit App ===================== #
st.set_page_config(page_title=" ✨option price stimulater✨")
st.markdown("Made by Karishma Reddy | Derivatives Project")


# ------------------- CSS for professional background -------by------------ #


st.title("🌻✨Option Pricing using Binomial | Black-Scholes Models | greeks along with recommendations✨")
st.markdown("### Compare Models, Scenarios, and Greeks for Indian Stocks")

# ------------------- User Inputs ------------------- #
stocks = {"HDFC Bank":"HDFCBANK.NS","Reliance":"RELIANCE.NS","Infosys":"INFY.NS"}
stock_name = st.selectbox("Select Stock", list(stocks.keys()))
symbol = stocks[stock_name]

option_type = st.selectbox("Option Type", ["call","put"])
strike = st.number_input("Strike Price (₹)", value=1000.0)

time_map = {"1 Month":1/12, "3 Months":0.25, "6 Months":0.5, "1 Year":1}
expiry_label = st.selectbox("Time to Expiry", list(time_map.keys()))
T = time_map[expiry_label]

sigma = st.slider("Volatility (%)", 5.0, 60.0, 25.0)/100
r = st.slider("Risk-free Rate (%)", 3.0, 10.0, 6.5)/100
steps = st.slider("Binomial Steps", 10, 500, 100)

model = st.selectbox("Select Option Pricing Model of your choice", ["Black-Scholes","Binomial"])

# ------------------- Fetch Live Stock Price ------------------- #
data = yf.download(symbol, period="6mo", progress=False)
S = float(data['Close'].iloc[-1])
st.markdown(f"📈 **Current {stock_name} Price: ₹{round(S,2)}**")

# ------------------- Calculate Prices & Greeks ------------------- #
if st.button("Calculate Prices & Greeks"):
    if model=="Black-Scholes":
        price = bs_price(S,strike,r,sigma,T,option_type)
        delta,gamma,theta,vega,rho = bs_greeks(S,strike,r,sigma,T,option_type)
    else:
        price = binomial_option(S,strike,r,sigma,T,steps,option_type)
        delta,gamma,theta,vega,rho = binomial_greeks(S,strike,r,sigma,T,steps,option_type)

    # Price Display
    st.subheader(f"Option Price ({model})")
    st.write(f"**Price:** ₹{round(price,2)}")

    # Greeks Table
    greek_df = pd.DataFrame({"Greek":["Delta","Gamma","Theta","Vega","Rho"],
                             "Value":[round(delta,4),round(gamma,4),round(theta,4),round(vega,4),round(rho,4)]})
    st.subheader("⚙️ Greeks & Sensitivities")
    st.dataframe(greek_df.set_index("Greek"))

    # Greeks Colorful Chart
    st.subheader("📈 Greeks Sensitivity Chart")
    greeks_names = ["Delta","Gamma","Theta","Vega","Rho"]
    greeks_values = [delta,gamma,theta,vega,rho]
    colors = ["#1976D2","#C2185B","#388E3C","#FBC02D","#7B1FA2"]  # Distinct colors

    fig, ax = plt.subplots()
    ax.bar(greeks_names, greeks_values, color=colors)
    ax.set_ylabel("Greek Value")
    ax.set_title("Option Greeks Sensitivity")
    st.pyplot(fig)

    # Greek Explanations
    st.markdown("""
    ### 🧠 Greek Analysis
    - **Delta:** Sensitivity to stock price changes.
    - **Gamma:** Rate of change of Delta.
    - **Theta:** Time decay of option.
    - **Vega:** Sensitivity to volatility.
    - **Rho:** Sensitivity to interest rates.
    """)

    # Buy/Sell Recommendation
    st.subheader("💡 Trading Insight")
    insight = ""
    if option_type=="call":
        if delta>0.6 and theta<0:
            insight="📈 BUY Call — likely to gain as stock rises."
        elif delta<0.3:
            insight="⚠️ WAIT — stock movement low."
        else:
            insight="💼 HOLD — moderate Delta, monitor."
    else:
        if delta<-0.6 and theta<0:
            insight="📉 BUY Put — bearish trend expected."
        elif delta>-0.3:
            insight="⚠️ WAIT — market not bearish enough."
        else:
            insight="💼 HOLD — moderate position."
    st.info(insight)

    # Option Price vs Volatility Chart
    vols = np.linspace(sigma*0.5,sigma*1.5,25)
    if model=="Black-Scholes":
        prices = [bs_price(S,strike,r,v,T,option_type) for v in vols]
    else:
        prices = [binomial_option(S,strike,r,v,T,steps,option_type) for v in vols]

    fig2, ax2 = plt.subplots()
    ax2.plot(vols*100,prices,label=model,color="royalblue", lw=2)
    ax2.set_xlabel("Volatility (%)")
    ax2.set_ylabel("Option Price (₹)")
    ax2.set_title("Option Price vs Volatility")
    ax2.legend()
    st.pyplot(fig2)
