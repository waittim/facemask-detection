/* Early theme and language boot. Blocking script in <head>.
   Language rules must stay aligned with the fallback in i18n.js. */
(function () {
    'use strict';

    var SUPPORTED = ['en', 'zh', 'es', 'fr', 'de', 'ja', 'pt', 'ko', 'it', 'ru'];
    var BCP47 = {
        en: 'en',
        zh: 'zh-Hans',
        es: 'es',
        fr: 'fr',
        de: 'de',
        ja: 'ja',
        pt: 'pt',
        ko: 'ko',
        it: 'it',
        ru: 'ru'
    };

    function normalizeLang(lang) {
        if (!lang) return null;
        lang = String(lang).toLowerCase().replace('_', '-');
        if (SUPPORTED.indexOf(lang) !== -1) return lang;
        var primary = lang.split('-')[0];
        if (primary === 'zh') return 'zh';
        if (SUPPORTED.indexOf(primary) !== -1) return primary;
        return null;
    }

    function detectLanguage() {
        var params = new URLSearchParams(window.location.search);
        var urlLang = normalizeLang(params.get('lang'));
        if (urlLang) {
            try { localStorage.setItem('wearmask.lang', urlLang); } catch (e) {}
            return urlLang;
        }
        try {
            var stored = normalizeLang(localStorage.getItem('wearmask.lang'));
            if (stored) return stored;
        } catch (e) {}
        var nav = normalizeLang(navigator.language || navigator.userLanguage);
        if (nav) return nav;
        if (navigator.languages) {
            for (var i = 0; i < navigator.languages.length; i++) {
                var candidate = normalizeLang(navigator.languages[i]);
                if (candidate) return candidate;
            }
        }
        return 'en';
    }

    function applyTheme() {
        var mode = 'auto';
        try { mode = localStorage.getItem('wearmask.theme') || 'auto'; } catch (e) {}
        var isDark = mode === 'dark' || (mode === 'auto' && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
        var root = document.documentElement;
        if (isDark) {
            root.classList.remove('light');
            root.classList.add('dark');
        } else {
            root.classList.remove('dark');
            root.classList.add('light');
        }
    }

    applyTheme();
    var lang = detectLanguage();
    document.documentElement.lang = BCP47[lang] || 'en';
    document.documentElement.setAttribute('data-lang', lang);
    document.documentElement.classList.add('i18n-pending');

    window.WearMaskBoot = {
        SUPPORTED: SUPPORTED.slice(),
        BCP47: BCP47,
        normalizeLang: normalizeLang,
        detectLanguage: detectLanguage
    };
})();
