import math


class BlackScholes:
    """
    Black-Scholes Option Pricing Model
    Supports European Call and Put Options.
    """

    def __init__(self, spot, strike, time, rate, volatility):
        self.S = spot
        self.K = strike
        self.T = time
        self.r = rate
        self.sigma = volatility

    def _cdf(self, x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    def d1(self):
        return (
            math.log(self.S / self.K)
            + (self.r + 0.5 * self.sigma ** 2) * self.T
        ) / (self.sigma * math.sqrt(self.T))

    def d2(self):
        return self.d1() - self.sigma * math.sqrt(self.T)

    def call_price(self):
        d1 = self.d1()
        d2 = self.d2()

        return (
            self.S * self._cdf(d1)
            - self.K * math.exp(-self.r * self.T) * self._cdf(d2)
        )

    def put_price(self):
        d1 = self.d1()
        d2 = self.d2()

        return (
            self.K * math.exp(-self.r * self.T) * self._cdf(-d2)
            - self.S * self._cdf(-d1)
        )


if __name__ == "__main__":

    model = BlackScholes(
        spot=25000,
        strike=25100,
        time=30 / 365,
        rate=0.06,
        volatility=0.20,
    )

    print("Call Price :", round(model.call_price(), 2))
    print("Put Price  :", round(model.put_price(), 2))
