function Navbar() {
  return (
    <nav className="navbar" aria-label="Main navigation">
      <a href="#episodes" className="navbar-brand">
        Eddsworld <span>Analytics</span>
      </a>

      <div className="navbar-links">
        <a href="#episodes">Episodes</a>
        <a href="#compare-eras">Compare Eras</a>
        <a href="#model-comparison">Models</a>
        <a href="#about-experiment">About</a>
      </div>
    </nav>
  );
}

export default Navbar;
