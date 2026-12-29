import {Component,type ReactNode} from 'react';

export class WorkspaceBoundary extends Component<{children:ReactNode},{message:string}>{
  state={message:''};
  static getDerivedStateFromError(error:unknown){
    return {message:error instanceof Error?error.message:String(error)};
  }
  render(){
    if(!this.state.message)return this.props.children;
    return <main className="dw-route-fallback">
      <section role="alert"><h1>Could not open this workspace</h1>
        <p>{this.state.message}</p>
        <p>Check the connection and available memory. Reloading clears temporary training sessions.</p>
        <button className="btn" onClick={()=>window.history.back()}>Go back</button>{' '}
        <button className="btn" onClick={()=>window.location.reload()}>Reload</button>
      </section>
    </main>;
  }
}
