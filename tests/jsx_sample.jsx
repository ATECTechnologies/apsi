// a comment with <b> in it
const re = /a<b>c/g;
function App({name, items, ...rest}) {
  const s = "not <jsx>";
  return (
    <div className="box" id={`x${1 + 1}`} {...rest} hidden>
      Hello {name}!   &amp; welcome
      <ul>{items.map(i => <li key={i}>{i * 2}</li>)}</ul>
      <>
        <br/>
        <Comp.Sub a="1" b={<i>x</i>} />
      </>
      {/* a comment */}
      {cond ? <b>yes</b> : null}
    </div>
  );
}
