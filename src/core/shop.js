// Google Play Billing and StoreKit, through the plugin @capgo/native-purchases. It answers only inside an app that has been built with that plugin (docs/mobil/SATIS.md);
// everywhere else, and in the app as it is delivered, provider() is null and the game sells nothing for money. The names of the articles are in src/game/market.js.
const cap = globalThis.Capacitor, NAME = 'NativePurchases';
const there = () => !!cap?.isNativePlatform?.() && !!cap.PluginHeaders?.some((h) => h.name === NAME), call = (method, options = {}) => cap.nativePromise(NAME, method, options);
const KIND = 'inapp', says = (e, what) => what.test(`${e?.code || ''} ${e?.message || e}`);

export async function provider() {
  if (!there()) return null; try { if (!(await call('isBillingSupported'))?.isBillingSupported) return null; } catch { return null; }
  // Android gives the state of a payment as a number: 1 paid, 2 still to come (cash, a parent who has to agree). iOS gives none, but tells what has been paid back
  const paid = (t) => !t.revocationDate && /^(|1|purchased)$/i.test(String(t.purchaseState ?? '')), proof = (t) => t.transactionId || t.orderId || t.purchaseToken || '';
  return {
    async products(ids) { const { products = [] } = await call('getProducts', { productIdentifiers: ids, productType: KIND }); return products.map((p) => ({ id: p.identifier, price: p.priceString })); },
    async buy(id) {
      let t; try { t = await call('purchaseProduct', { productIdentifier: id, productType: KIND, quantity: 1 }); }
      catch (e) { if (says(e, /cancel/i)) return null; if (says(e, /pending/i)) return { id, pending: true }; if (says(e, /ALREADY_OWNED/i)) return (await this.owned()).find((o) => o.id === id) || { id }; throw e; }
      return paid(t) ? { id: t.productIdentifier || id, transaction: proof(t) } : { id, pending: true };
    },
    async owned() { const { purchases = [] } = await call('getPurchases', { productType: KIND }); return purchases.filter(paid).map((t) => ({ id: t.productIdentifier, transaction: proof(t) })); },
    // Android: a payment is given back after three days when the app has not confirmed it, which can fail when the app is closed at that moment. Done again at every start, unseen
    async tidy() { if (cap.getPlatform?.() === 'android') await call('restorePurchases'); },
    // The button "Satın almaları geri yükle", which Apple asks for: on an iPhone the player signs in at the store again
    async refresh() { await call('restorePurchases'); },
  };
}
