// Onglets et bouton « Copier » des blocs de code
document.querySelectorAll('.code').forEach((bloc) => {
  const onglets = [...bloc.querySelectorAll('[role=tab]')];
  const panneaux = [...bloc.querySelectorAll('.panel')];

  const choisir = (n) => {
    onglets.forEach((o, i) => {
      o.setAttribute('aria-selected', i === n);
      o.tabIndex = i === n ? 0 : -1;
    });
    panneaux.forEach((p, i) => { p.hidden = i !== n; });
  };

  onglets.forEach((onglet, i) => {
    onglet.addEventListener('click', () => choisir(i));
    onglet.addEventListener('keydown', (e) => {
      const pas = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!pas) return;
      const n = (i + pas + onglets.length) % onglets.length;
      choisir(n);
      onglets[n].focus();
    });
  });

  panneaux.forEach((panneau) => {
    const bouton = panneau.querySelector('.bar button');
    bouton.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(panneau.querySelector('code').textContent);
        bouton.textContent = 'Copié';
      } catch {
        bouton.textContent = 'Copie impossible';
      }
      setTimeout(() => { bouton.textContent = 'Copier'; }, 1800);
    });
  });
});
