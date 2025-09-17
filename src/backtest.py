# src/backtest.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from src.data import load_data
from src.features import create_features

def calculate_strategy_metrics(returns, benchmark_returns, risk_free_rate=0.02):
    """Calculate comprehensive strategy metrics"""
    if len(returns) == 0:
        return {}
    
    # Cumulative returns
    cumulative_returns = (1 + returns).cumprod()
    benchmark_cumulative = (1 + benchmark_returns).cumprod()
    
    # Total returns
    total_return = cumulative_returns.iloc[-1] - 1
    benchmark_return = benchmark_cumulative.iloc[-1] - 1
    
    # Annualized returns
    days = len(returns)
    annualized_return = (1 + total_return) ** (252 / days) - 1
    annualized_benchmark = (1 + benchmark_return) ** (252 / days) - 1
    
    # Sharpe ratio (annualized)
    excess_returns = returns - risk_free_rate / 252
    sharpe_ratio = np.sqrt(252) * excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0
    
    # Sortino ratio (annualized)
    downside_returns = excess_returns[excess_returns < 0]
    downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
    sortino_ratio = np.sqrt(252) * excess_returns.mean() / downside_std if downside_std > 0 else 0
    
    # Maximum drawdown
    running_max = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = drawdown.min()
    
    # Calmar ratio
    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
    
    # Win rate and profit factor
    winning_trades = (returns > 0).sum()
    total_trades = len(returns)
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Average win/loss
    avg_win = returns[returns > 0].mean() if winning_trades > 0 else 0
    avg_loss = returns[returns < 0].mean() if (total_trades - winning_trades) > 0 else 0
    win_loss_ratio = avg_win / abs(avg_loss) if avg_loss != 0 else float('inf')
    
    # Volatility
    volatility = returns.std() * np.sqrt(252)
    
    # Beta and Alpha
    covariance = np.cov(returns, benchmark_returns)[0, 1]
    benchmark_variance = benchmark_returns.var()
    beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
    alpha = annualized_return - (risk_free_rate + beta * (annualized_benchmark - risk_free_rate))
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'benchmark_return': benchmark_return,
        'annualized_benchmark': annualized_benchmark,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'max_drawdown': max_drawdown,
        'calmar_ratio': calmar_ratio,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'win_loss_ratio': win_loss_ratio,
        'volatility': volatility,
        'alpha': alpha,
        'beta': beta,
        'total_trades': total_trades,
        'winning_trades': winning_trades
    }

def run_backtest(ticker, horizon, cost_bps=10.0, probability_threshold=0.55):
    """Run comprehensive backtest for trading strategy"""
    try:
        # Load data
        df = load_data(ticker)
        if len(df) < 100:  # Need sufficient data
            return {"error": "Insufficient data for backtest"}
        
        # Create features
        df = create_features(df, ticker, target_horizon=horizon)
        df = df.dropna()
        
        if len(df) < 50:  # Need sufficient data after processing
            return {"error": "Insufficient data after feature processing"}
        
        # Simple strategy based on RSI and MACD
        df['signal'] = ((df['rsi_14'] > 50) & 
                        (df['macd'] > df['macd_signal']) & 
                        (df['Close'] > df['rolling_mean_21']))
        df['position'] = df['signal'].astype(int)
        
        # Calculate strategy returns
        df['strategy_returns'] = df['position'].shift(1) * df['returns']
        
        # Apply transaction costs
        df['position_changes'] = df['position'].diff().abs()
        df['transaction_costs'] = df['position_changes'] * (cost_bps / 10000)
        df['strategy_returns_net'] = df['strategy_returns'] - df['transaction_costs']
        
        # Buy and hold benchmark
        df['bh_returns'] = df['returns']
        
        # Drop NaN values from returns
        strategy_returns = df['strategy_returns_net'].dropna()
        bh_returns = df['bh_returns'].dropna()
        
        # Ensure both series have the same index
        common_index = strategy_returns.index.intersection(bh_returns.index)
        strategy_returns = strategy_returns.loc[common_index]
        bh_returns = bh_returns.loc[common_index]
        
        if len(strategy_returns) == 0:
            return {"error": "No valid returns data after processing"}
        
        # Calculate metrics
        metrics = calculate_strategy_metrics(strategy_returns, bh_returns)
        
        # Add additional metrics
        metrics['exposure'] = df['position'].mean()
        metrics['turnover'] = df['position_changes'].mean()
        metrics['avg_holding_period'] = calculate_avg_holding_period(df['position'])
        
        # Equity curve data for plotting
        equity_curve = (1 + strategy_returns).cumprod()
        benchmark_curve = (1 + bh_returns).cumprod()
        
        metrics['equity_curve'] = equity_curve.tolist()
        metrics['benchmark_curve'] = benchmark_curve.tolist()
        metrics['dates'] = equity_curve.index.strftime('%Y-%m-%d').tolist()
        
        return metrics
        
    except Exception as e:
        return {"error": f"Backtest failed: {str(e)}"}

def calculate_avg_holding_period(positions):
    """Calculate average holding period in days"""
    if len(positions) == 0:
        return 0
    
    holding_periods = []
    current_hold = 0
    
    for i in range(1, len(positions)):
        if positions.iloc[i] == 1 and positions.iloc[i-1] == 0:
            # Entry point
            current_hold = 1
        elif positions.iloc[i] == 1 and positions.iloc[i-1] == 1:
            # Continue holding
            current_hold += 1
        elif positions.iloc[i] == 0 and positions.iloc[i-1] == 1:
            # Exit point
            holding_periods.append(current_hold)
            current_hold = 0
    
    return np.mean(holding_periods) if holding_periods else 0

def run_backtest_comparison(ticker, horizons=[1, 7, 30], cost_bps=10.0):
    """Run backtest for multiple horizons"""
    results = {}
    
    for horizon in horizons:
        result = run_backtest(ticker, horizon, cost_bps)
        results[f'h{horizon}'] = result
    
    return results