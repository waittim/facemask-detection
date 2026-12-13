/* Page analytics for the hosted site. No dependency on the detector or camera. */
(function () {
    'use strict';

    var origin = 'https://facemask-detection.com';
    var id = 'G-ZJ6JEE5PWX';
    var key = 'wearmask.analytics.v1';
    var lifetime = 180 * 86400;
    var canonical = document.querySelector('link[rel="canonical"]');
    var footer = document.querySelector('.site-footer-nav');
    if (location.origin !== origin || !canonical || !footer || document.getElementById('analytics-choice')) return;

    // Use only the published page URL and referring origin, even on ?lang= links.
    var page = new URL(canonical.href);
    if (page.origin !== origin) return;
    var referrer = '';
    if (/^https?:\/\//.test(document.referrer)) referrer = new URL(document.referrer).origin + '/';

    var disableKey = 'ga-disable-' + id;
    if (window[disableKey] === true) return;
    var loaded = false;
    var current;
    var revision = 0;

    // Read only the country from Cloudflare on our own origin. Never persist the
    // trace or send it to GA. An unavailable or ambiguous result stays cookieless.
    async function regionalDefault() {
        var timer;
        try {
            var controller = new AbortController();
            timer = setTimeout(function () { controller.abort(); }, 2500);
            var response = await fetch('/cdn-cgi/trace', {
                mode: 'same-origin', credentials: 'omit', cache: 'no-store',
                redirect: 'error', referrerPolicy: 'no-referrer', signal: controller.signal
            });
            if (!response.ok || !/^text\/plain\b/i.test(response.headers.get('content-type'))) return null;
            var countries = (await response.text()).split(/\r?\n/).filter(function (line) {
                return line.indexOf('loc=') === 0;
            });
            if (countries.length === 1 && /^loc=(US|AU|NZ)$/.test(countries[0])) return true;
        } catch (e) { /* No network or a timeout. */ }
        finally { clearTimeout(timer); }
        return null;
    }

    function clearCookies() {
        ['_ga', '_ga_' + id.slice(2)].forEach(function (name) {
            var expiry = name + '=; Max-Age=0; Path=/; Secure';
            try {
                document.cookie = expiry;
                document.cookie = expiry + '; Domain=' + location.hostname;
            } catch (e) { /* Browser storage may be disabled. */ }
        });
    }

    // true = analytics cookies, null = cookieless signals, false = explicit opt-out.
    function measure(choice) {
        if (current === choice) return;
        current = choice;
        var storage = choice === true ? 'granted' : 'denied';
        window[disableKey] = choice === false;
        if (loaded) {
            window.gtag('consent', 'update', { analytics_storage: storage });
        }
        if (choice === false) {
            clearCookies();
            return;
        }
        if (loaded) return;
        loaded = true;
        window.dataLayer = window.dataLayer || [];
        window.gtag = function () { window.dataLayer.push(arguments); };
        window.gtag('consent', 'default', {
            analytics_storage: storage,
            ad_storage: 'denied',
            ad_user_data: 'denied',
            ad_personalization: 'denied'
        });
        window.gtag('set', 'ads_data_redaction', true);
        window.gtag('js', new Date());
        window.gtag('config', id, {
            page_location: origin + page.pathname,
            page_referrer: referrer,
            page_title: document.title,
            allow_google_signals: false,
            allow_ad_personalization_signals: false,
            cookie_expires: lifetime,
            cookie_update: false
        });

        var script = document.createElement('script');
        script.async = true;
        script.referrerPolicy = 'no-referrer';
        script.src = 'https://www.googletagmanager.com/gtag/js?id=' + id;
        document.head.appendChild(script);
    }

    // Insert before the site's normal i18n pass so language changes work in place.
    var panel = document.createElement('section');
    panel.id = 'analytics-choice';
    panel.hidden = true;
    panel.setAttribute('aria-labelledby', 'analytics-message');
    panel.innerHTML =
        '<p><span id="analytics-message" aria-live="polite" data-i18n="analytics.pending">Checking analytics settings…</span> ' +
        '<span data-i18n="analytics.onDevice">Camera images and detection results always stay on your device.</span> ' +
        '<a href="/privacy/#analytics" data-i18n="analytics.details">Learn more</a></p>' +
        '<div><button type="button" data-i18n="analytics.decline">Decline analytics</button>' +
        '<button type="button" data-i18n="analytics.allow">Allow cookies</button></div>';
    var message = panel.querySelector('#analytics-message');
    var messages = {
        prompt: 'We use Google Analytics to measure site usage without cookies by default. Allow cookies to help us measure returning visits.',
        regionalEnabled: 'Analytics cookies are on by default in your region. Google Analytics uses them to measure returning visits.',
        enabled: 'You’ve allowed analytics cookies. Google Analytics uses them to measure returning visits.',
        disabled: 'Google Analytics is off. We’re no longer measuring your visits.'
    };
    var decline = panel.querySelector('[data-i18n="analytics.decline"]');
    var allow = panel.querySelector('[data-i18n="analytics.allow"]');
    var settings = document.createElement('button');
    settings.type = 'button';
    settings.setAttribute('aria-controls', panel.id);
    settings.setAttribute('aria-expanded', 'false');
    settings.setAttribute('data-i18n', 'analytics.settings');
    settings.textContent = 'Analytics settings';
    footer.appendChild(settings);
    var main = document.getElementById('main-content');
    main.prepend(panel);

    function readChoice() {
        try {
            var saved = JSON.parse(localStorage.getItem(key));
            if (saved && saved.allowed === false) return false;
            if (saved && saved.allowed === true && Number.isFinite(saved.expires) && saved.expires > Date.now()) return true;
        } catch (e) { /* Storage can be unavailable in private browsing. */ }
        return null;
    }

    function showPanel(visible) {
        panel.hidden = !visible;
        settings.setAttribute('aria-expanded', String(visible));
    }

    function render(choice, regional) {
        var state = 'prompt';
        if (choice === true) state = regional ? 'regionalEnabled' : 'enabled';
        if (choice === false) state = 'disabled';
        var path = 'analytics.' + state;
        // Keep the active translation key for language switches after a choice.
        message.setAttribute('data-i18n', path);
        message.textContent = window.WearMaskI18n ? window.WearMaskI18n.t(path, messages[state]) : messages[state];
        allow.setAttribute('aria-pressed', String(choice === true));
        decline.setAttribute('aria-pressed', String(choice === false));
        // Keep an open footer panel in place when a lookup or another tab updates it.
        if (panel.parentNode === main) showPanel(choice === null);
        measure(choice);
    }

    async function restore() {
        var pending = ++revision;
        var choice = readChoice();
        var regional = choice === null;
        if (regional) choice = await regionalDefault();
        // A click or another tab may have changed the choice during the lookup.
        if (pending === revision) render(choice, regional);
    }

    function choose(allowed) {
        revision++;
        try {
            localStorage.setItem(key, JSON.stringify({ allowed: allowed, expires: Date.now() + lifetime * 1000 }));
        } catch (e) { /* Keep the choice for this page if it cannot be saved. */ }
        showPanel(false);
        render(allowed, false);
        if (panel.parentNode === main) main.focus({ preventScroll: true });
        else settings.focus({ preventScroll: true });
    }

    settings.addEventListener('click', function () {
        var close = !panel.hidden && panel.parentNode !== main;
        document.querySelector('.site-footer').prepend(panel);
        showPanel(!close);
        if (!close) {
            panel.scrollIntoView({ block: 'nearest' });
            decline.focus({ preventScroll: true });
        }
    });
    decline.addEventListener('click', function () { choose(false); });
    allow.addEventListener('click', function () { choose(true); });
    window.addEventListener('storage', function (event) {
        if (event.key === key || event.key === null) restore();
    });
    window.addEventListener('pageshow', function (event) {
        if (event.persisted) restore();
    });
    restore();
})();
