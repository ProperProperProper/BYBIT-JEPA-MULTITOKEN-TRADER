Name:           bybit-btc-trader
Version:        0.1.1
Release:        1%{?dist}
Summary:        BYBIT-JEPA-MULTITOKEN-TRADER — Unified multi-token backtester, Deep JEPA AI, and paper trader

License:        MIT
URL:            https://github.com/bybit-btc-trader/bybit-btc-trader
Source0:        %{name}-%{version}.tar.gz

BuildRequires:  cargo
BuildRequires:  rust
BuildRequires:  systemd-rpm-macros

%description
BYBIT-JEPA-MULTITOKEN-TRADER is a unified Rust CLI and runtime for multi-token
historical backtesting, Deep Neural JEPA feature/model workflows, and simulated
paper trading. Live exchange order execution is strictly disabled and gated by
default.

%prep
%autosetup -n %{name}-%{version}

%build
cargo build --manifest-path app/Cargo.toml --release --bin bybit-btc-trader

%install
install -Dm0755 app/target/release/bybit-btc-trader %{buildroot}%{_bindir}/bybit-btc-trader
install -Dm0644 packaging/bybit-btc-trader.desktop %{buildroot}%{_datadir}/applications/bybit-btc-trader.desktop
install -Dm0644 packaging/bybit-btc-trader.service %{buildroot}%{_userunitdir}/bybit-btc-trader.service

%files
%doc README.md
%{_bindir}/bybit-btc-trader
%{_datadir}/applications/bybit-btc-trader.desktop
%{_userunitdir}/bybit-btc-trader.service

%changelog
* Thu Dec 24 2026 Bybit BTC Trader Maintainers <maintainers@example.com> - 0.1.1-1
- Initial unified bybit-btc-trader RPM package (paper/backtest/jepa; live gated)
