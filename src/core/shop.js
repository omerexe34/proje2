// Google Play Billing and StoreKit, through the plugin @capgo/native-purchases. It answers only inside an app that has been built with that plugin (docs/mobil/SATIS.md);
// everywhere else, and in the app as it is delivered, provider() is null and the game sells nothing for money. The names of the articles are in src/game/market.js.
const cap = globalThis.Capacitor, NAME = 'NativePurchases';
const there = () => !!cap?.isNativePlatform?.() && !!cap.PluginHeaders?.some((h) => h.name === NAME), call = (method, options = {}) => cap.nativePromise(NAME, method, options);
const KIND = 'inapp', stopped = (e) => /cancel/i.test(`${e?.code || ''} ${e?.message || e}`);

export async function provider() {
  if (!there()) return null; try { if (!(await call('isBillingSupported'))?.isBillingSupported) return null; } catch { return null; }
  // Android tells of a payment that is still to come (cash, a parent who has to agree) with purchaseState 2 or 'PENDING'; what has been given back is no longer owned
  const paid = (t) => !t.revocationDate && !waits(t), waits = (t) => /^(2|pending)$/i.test(String(t.purchaseState ?? ''));
  return {
    async products(ids) { const { products = [] } = await call('getProducts', { productIdentifiers: ids, productType: KIND }); return products.map((p) => ({ id: p.identifier, price: p.priceString })); },
    async buy(id) { let t; try { t = await call('purchaseProduct', { productIdentifier: id, productType: KIND, quantity: 1 }); } catch (e) { if (stopped(e)) return null; throw e; } if (waits(t)) return { id, pending: true }; return { id: t.productIdentifier || id, transaction: t.transactionId || t.orderId || t.purchaseToken || '' }; },
    async owned() { const { purchases = [] } = await call('getPurchases', { productType: KIND }); return purchases.filter(paid).map((t) => ({ id: t.productIdentifier, transaction: t.transactionId || t.orderId || t.purchaseToken || '' })); },
    // The button "Satın almaları geri yükle", which Apple asks for: signs in at the store again
    async refresh() { await call('restorePurchases'); },
  };
}
